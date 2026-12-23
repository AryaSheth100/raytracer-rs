// Fullscreen display pass: reads raw accumulation buffer or denoiser output buffer,
// applies exposure + ACES/Reinhard tonemapping + optional sRGB OETF directly to
// the swapchain or offscreen texture without any CPU readback.

struct DisplayUniforms {
    width: u32,
    height: u32,
    sample_count: u32,
    use_denoised: u32,
    exposure_ev: f32,
    tonemap_mode: u32, // 0 = ACES, 1 = Reinhard, 2 = Clamp
    encode_srgb: u32,  // 1 = apply sRGB OETF (linear target format), 0 = target is *Srgb
    // Columns left of this show the plain image instead of the denoised one (0 = off).
    raw_columns: u32,
};

@group(0) @binding(0) var<uniform> params: DisplayUniforms;
@group(0) @binding(1) var<storage, read> accum_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> denoise_buf: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (params.sample_count == 0u || params.width == 0u || params.height == 0u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let px = min(u32(clamp(in.uv.x, 0.0, 0.999999) * f32(params.width)), params.width - 1u);
    let py = min(u32(clamp(in.uv.y, 0.0, 0.999999) * f32(params.height)), params.height - 1u);
    let idx = py * params.width + px;

    var linear_rgb: vec3<f32>;
    if (params.use_denoised != 0u && px >= params.raw_columns) {
        linear_rgb = denoise_buf[idx].xyz;
    } else {
        linear_rgb = accum_buf[idx * 3u].xyz / f32(params.sample_count);
    }

    let exposed = max(linear_rgb * exp2(params.exposure_ev), vec3<f32>(0.0));
    var mapped: vec3<f32>;
    if (params.tonemap_mode == 0u) {
        mapped = tonemap_aces(exposed);
    } else if (params.tonemap_mode == 1u) {
        mapped = exposed / (vec3<f32>(1.0) + exposed);
    } else {
        mapped = clamp(exposed, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let out_rgb = select(mapped, linear_to_srgb(mapped), params.encode_srgb != 0u);
    return vec4<f32>(out_rgb, 1.0);
}
