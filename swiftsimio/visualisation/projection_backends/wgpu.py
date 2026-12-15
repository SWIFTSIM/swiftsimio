"""Project Wendland-C2 splats using WebGPU."""

from contextlib import ExitStack
from functools import lru_cache

import numpy as np

from swiftsimio.optional_packages import WGPU_AVAILABLE, wgpu
from swiftsimio.visualisation.projection_backends.kernels import kernel_gamma


_SPLAT_WGSL = """
struct Params {
    box: vec4<f32>, // box sizes and first periodic shifts
    counts: vec4<u32>, // particle count, number of x copies, resolution
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> particles: array<vec4<f32>>;
struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) particle: vec4<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vertex: u32,
           @builtin(instance_index) index: u32) -> Vertex {
    let particle = particles[index % p.counts.x];
    let tile = index / p.counts.x;
    let shift = vec2<f32>(f32(tile % p.counts.y), f32(tile / p.counts.y));
    let centre = particle.xy + (shift + p.box.zw) * p.box.xy;
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0,-1.0), vec2<f32>(1.0,-1.0), vec2<f32>(-1.0,1.0),
        vec2<f32>(-1.0,1.0), vec2<f32>(1.0,-1.0), vec2<f32>(1.0,1.0));
    let xy = centre + corners[vertex] * particle.z;
    var out: Vertex;
    // Framebuffer rows increase downwards; return rows in increasing physical y.
    out.position = vec4<f32>(2.0*xy.x-1.0, 1.0-2.0*xy.y, 0.0, 1.0);
    out.particle = vec4<f32>(centre, particle.zw);
    return out;
}
@fragment
fn fs_main(in: Vertex) -> @location(0) f32 {
    // Evaluate from pixel centres to avoid rasterizer vertex/interpolation rounding.
    let coord = (in.position.xy / f32(p.counts.z) - in.particle.xy) / in.particle.z;
    let r = length(coord);
    if (r >= 1.0) { discard; }
    let t = 1.0-r;
    let kernel = 2.22817109 * t*t*t*t * (1.0+4.0*r);
    return in.particle.w * kernel;
}
"""


@lru_cache(maxsize=1)
def _get_pipeline() -> tuple:
    """
    Create the device and additive splat pipeline on first use.

    Returns
    -------
    tuple[wgpu.GPUDevice, wgpu.GPURenderPipeline]
        WebGPU device and the pipeline for additive kernel deposition.
    """
    if not WGPU_AVAILABLE:
        raise ImportError("The wgpu projection backend requires swiftsimio[wgpu].")

    adapter = wgpu.gpu.request_adapter_sync()
    if "float32-blendable" not in adapter.features:
        raise RuntimeError(
            "The wgpu projection backend requires a GPU supporting float32-blendable."
        )
    device = adapter.request_device_sync(required_features=["float32-blendable"])
    module = device.create_shader_module(code=_SPLAT_WGSL)
    blend = dict(operation="add", src_factor="one", dst_factor="one")
    pipeline = device.create_render_pipeline(
        layout="auto",
        vertex=dict(module=module, entry_point="vs_main"),
        primitive=dict(topology="triangle-list"),
        fragment=dict(
            module=module,
            entry_point="fs_main",
            targets=[dict(format="r32float", blend=dict(color=blend, alpha=blend))],
        ),
    )
    return device, pipeline


def scatter(
    x: np.ndarray,
    y: np.ndarray,
    m: np.ndarray,
    h: np.ndarray,
    res: int,
    box_x: float = 0.0,
    box_y: float = 0.0,
) -> np.ndarray:
    """
    Project particles with additive GPU splats.

    Parameters
    ----------
    x, y : np.ndarray
        One-dimensional positions in coordinates scaled to the image domain [0, 1].
        Particles outside the domain contribute if their kernels overlap it.
    m : np.ndarray
        Particle weights (e.g. masses), including signed values.
    h : np.ndarray
        Nonnegative smoothing lengths in the same coordinates as x and y.
    res : int
        Number of pixels along each image axis.
    box_x, box_y : float, optional
        Periodic box sizes in the same coordinates. Zero disables wrapping.

    Returns
    -------
    np.ndarray
        Float32 grid of shape (res, res), indexed by x then y.

    Notes
    -----
    Requires the optional ``swiftsimio[wgpu]`` dependency and a WebGPU device
    supporting ``float32-blendable``. Availability is checked in
    ``optional_packages``; the device is created only on first use. No canvas,
    window or event loop is needed. Batches sized to the device's buffer and
    storage binding limits accumulate into a single-channel float32 texture.
    The texture is read back to the CPU after all batches. The projection API
    handles units and rotations.

    Uses the 2D Wendland-C2 kernel with support radius ``1.897367*h``. Support
    radii smaller than two pixels are broadened to two pixels, with an amplitude
    correction preserving the analytic integral. Pixel-centre
    sampling does not guarantee discrete mass conservation. There is no colour
    mapping or weighted-mean division. ``parallel=True`` uses the same GPU
    implementation.
    """
    if not isinstance(res, (int, np.integer)) or res <= 0:
        raise ValueError("res must be a positive integer")
    arrays = [np.asarray(a, dtype=np.float64) for a in (x, y, m, h)]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("x, y, m and h must be one-dimensional arrays of equal length")
    if any(not np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("x, y, m and h must contain only finite values")
    x, y, m, h = arrays
    if (
        np.any(h < 0)
        or not np.all(np.isfinite([box_x, box_y]))
        or min(box_x, box_y) < 0
    ):
        raise ValueError(
            "Smoothing lengths and box sizes must be finite and nonnegative"
        )
    image = np.zeros((res, res), dtype=np.float32)
    if not len(x) or not np.any(m):
        return image

    device, pipeline = _get_pipeline()
    particle_size = 4 * np.dtype(np.float32).itemsize  # WGSL vec4<f32>
    max_particle_bytes = min(
        device.limits["max-buffer-size"],
        device.limits["max-storage-buffer-binding-size"],
    )
    batch_size = min(len(x), max_particle_bytes // particle_size)
    radius = np.maximum(kernel_gamma * h, 2.0 / res)
    coefficients = m / radius**2
    scale = np.max(np.abs(coefficients))
    particle_data = np.empty((batch_size, 4), dtype=np.float32)
    # Use the same periodic shifts as the CPU backends.
    nx, ny = [1 if b == 0 else int(np.ceil(1 / b)) + 2 for b in (box_x, box_y)]
    params = np.zeros(8, dtype=np.float32)
    params[:4] = box_x, box_y, -int(box_x > 0), -int(box_y > 0)
    counts = params.view(np.uint32)[4:7]
    counts[1:] = nx, res

    queue = device.queue
    with ExitStack() as resources:
        particle_buffer = device.create_buffer(
            size=particle_data.nbytes,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        resources.callback(particle_buffer.destroy)
        uniform = device.create_buffer(
            size=params.nbytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        resources.callback(uniform.destroy)
        texture = device.create_texture(
            size=(res, res, 1),
            format="r32float",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
        )
        resources.callback(texture.destroy)
        view = texture.create_view()
        bind = device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                dict(binding=0, resource=dict(buffer=uniform)),
                dict(binding=1, resource=dict(buffer=particle_buffer)),
            ],
        )
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            batch = slice(start, stop)
            count = stop - start
            particles = particle_data[:count]
            particles[:, 0] = x[batch]
            particles[:, 1] = y[batch]
            particles[:, 2] = radius[batch]
            particles[:, 3] = coefficients[batch] / scale
            counts[0] = count
            queue.write_buffer(particle_buffer, 0, particles)
            queue.write_buffer(uniform, 0, params)

            encoder = device.create_command_encoder()
            render = encoder.begin_render_pass(
                color_attachments=[
                    dict(
                        view=view,
                        resolve_target=None,
                        clear_value=(0, 0, 0, 0),
                        load_op="clear" if start == 0 else "load",
                        store_op="store",
                    )
                ]
            )
            render.set_pipeline(pipeline)
            render.set_bind_group(0, bind)
            render.draw(6, count * nx * ny)
            render.end()
            # Submit this draw before queuing writes for the next batch.
            queue.submit([encoder.finish()])

        pixels = queue.read_texture(
            dict(texture=texture), dict(bytes_per_row=res * 4), (res, res, 1)
        )
        # WebGPU returns (y, x); the projection API expects (x, y).
        image[:] = np.frombuffer(pixels, np.float32).reshape(res, res).T * scale
    return image


scatter_parallel = scatter
