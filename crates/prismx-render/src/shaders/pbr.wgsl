// prismx GPU PBR + Shadow + HDRI Environment Shader (Linear Rgba16Float HDR Target)

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    env_solid: vec4<f32>,         // rgb = color, w = env_kind (0 solid, 1 transparent, 2 gradient, 3 hdri)
    env_zenith: vec4<f32>,
    env_horizon: vec4<f32>,
    env_ground: vec4<f32>,        // rgb = ground, w = env_intensity
    misc: vec4<f32>,              // x = env_rot_rad, y = light_count, z = has_shadow_map, w = unused
};

struct ObjectData {
    model: mat4x4<f32>,
    normal_mat_0: vec4<f32>,
    normal_mat_1: vec4<f32>,
    normal_mat_2: vec4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,        // x = metallic, y = roughness, z = clearcoat, w = transmission
    emissive: vec4<f32>,
    proc_params0: vec4<f32>,      // x = kind, y = scale, z = octaves, w = axis
    proc_a: vec4<f32>,
    proc_b: vec4<f32>,
};

struct GpuLight {
    pos_or_dir: vec4<f32>,        // w = kind (0 dir, 1 point, 2 spot, 3 area)
    target_or_extra: vec4<f32>,
    color_intensity: vec4<f32>,   // rgb = color, w = intensity
    cone_params: vec4<f32>,       // x = cos_inner, y = cos_outer, z = area_w, w = area_h
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> objects: array<ObjectData>;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;

@group(1) @binding(0) var env_tex: texture_2d<f32>;
@group(1) @binding(1) var tex_sampler: sampler;
@group(1) @binding(2) var shadow_map: texture_depth_2d;
@group(1) @binding(3) var shadow_sampler: sampler_comparison;

@group(2) @binding(0) var base_tex: texture_2d<f32>;
@group(2) @binding(1) var base_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) obj_idx: u32,
};

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn eval_env(dir_in: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir_in);
    let kind = i32(globals.env_solid.w + 0.5);
    let phi = atan2(d.z, d.x) + globals.misc.x;
    let u = ((phi % TAU) + TAU) % TAU / TAU;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    let hdri_rgb = textureSampleLevel(env_tex, tex_sampler, vec2<f32>(u, v), 0.0).rgb * globals.env_ground.w;

    if (kind == 0) {
        return globals.env_solid.rgb;
    } else if (kind == 1) {
        return vec3<f32>(0.0, 0.0, 0.0);
    } else if (kind == 2) {
        let y = clamp(d.y, -1.0, 1.0);
        if (y >= 0.0) {
            let t = pow(y, 0.6);
            return mix(globals.env_horizon.rgb, globals.env_zenith.rgb, t);
        } else {
            let t = pow(-y, 0.5);
            return mix(globals.env_horizon.rgb, globals.env_ground.rgb, t);
        }
    } else {
        return hdri_rgb;
    }
}

// --- Shadow Pass ---
@vertex
fn vs_shadow(input: VertexIn, @builtin(instance_index) inst_idx: u32) -> @builtin(position) vec4<f32> {
    let obj = objects[inst_idx];
    let wp = obj.model * vec4<f32>(input.position, 1.0);
    return globals.shadow_view_proj * wp;
}

// --- Skybox Pass ---
struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var pts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: SkyOut;
    let p = pts[vid];
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far_clip = globals.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let far_world = far_clip.xyz / far_clip.w;
    let dir = normalize(far_world - globals.cam_pos.xyz);
    let rgb = eval_env(dir);
    return vec4<f32>(rgb, 1.0);
}

// --- Main PBR Mesh Pass ---
@vertex
fn vs_main(input: VertexIn, @builtin(instance_index) inst_idx: u32) -> VertexOut {
    let obj = objects[inst_idx];
    let wp = obj.model * vec4<f32>(input.position, 1.0);
    let nm = mat3x3<f32>(obj.normal_mat_0.xyz, obj.normal_mat_1.xyz, obj.normal_mat_2.xyz);
    var out: VertexOut;
    out.clip_pos = globals.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize(nm * input.normal);
    out.uv = input.uv;
    out.obj_idx = inst_idx;
    return out;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-5);
    let gl = n_dot_l / max(n_dot_l * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

fn eval_pbr_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f = fresnel_schlick(v_dot_h, f0);
    let d = d_ggx(n_dot_h, roughness);
    let g = g_smith(n_dot_v, n_dot_l, roughness);
    let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    var total = kd * albedo / PI + spec;

    if (clearcoat > 0.0) {
        let fc = fresnel_schlick(v_dot_h, vec3<f32>(0.04)).x;
        let dc = d_ggx(n_dot_h, 0.08);
        let gc = g_smith(n_dot_v, n_dot_l, 0.08);
        total += vec3<f32>(clearcoat * (dc * gc * fc) / max(4.0 * n_dot_v * n_dot_l, 1e-4));
    }
    return total * n_dot_l;
}

fn hash3_r(p: vec3<i32>) -> f32 {
    let n = p.x * 15731 + p.y * 789221 + p.z * 1376312589;
    let u_n = bitcast<u32>(n);
    var m = (u_n ^ (u_n >> 13u)) * 1274126177u;
    m = m ^ (m >> 16u);
    return f32(m & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn value_noise_r(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let ip = vec3<i32>(i32(fl.x), i32(fl.y), i32(fl.z));
    let f = p - fl;
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let x00 = mix(hash3_r(ip + vec3<i32>(0, 0, 0)), hash3_r(ip + vec3<i32>(1, 0, 0)), s.x);
    let x10 = mix(hash3_r(ip + vec3<i32>(0, 1, 0)), hash3_r(ip + vec3<i32>(1, 1, 0)), s.x);
    let x01 = mix(hash3_r(ip + vec3<i32>(0, 0, 1)), hash3_r(ip + vec3<i32>(1, 0, 1)), s.x);
    let x11 = mix(hash3_r(ip + vec3<i32>(0, 1, 1)), hash3_r(ip + vec3<i32>(1, 1, 1)), s.x);
    return mix(mix(x00, x10, s.y), mix(x01, x11, s.y), s.z);
}

fn eval_proc_color(obj: ObjectData, wp: vec3<f32>) -> vec3<f32> {
    let kind = i32(obj.proc_params0.x + 0.5);
    let sc = max(obj.proc_params0.y, 1e-4);
    if (kind == 1) {
        let q = floor(wp * sc + vec3<f32>(1e-4));
        let parity = (i32(q.x) + i32(q.y) + i32(q.z)) & 1;
        return select(obj.proc_b.rgb, obj.proc_a.rgb, parity == 0);
    } else if (kind == 2) {
        let octs = clamp(i32(obj.proc_params0.z + 0.5), 1, 8);
        var amp = 0.5;
        var freq = sc;
        var sum = 0.0;
        var norm = 0.0;
        for (var o = 0; o < octs; o = o + 1) {
            sum += amp * value_noise_r(wp * freq);
            norm += amp;
            freq *= 2.02;
            amp *= 0.5;
        }
        return mix(obj.proc_a.rgb, obj.proc_b.rgb, clamp(sum / max(norm, 1e-5), 0.0, 1.0));
    } else if (kind == 3) {
        let axis = i32(obj.proc_params0.w + 0.5);
        var coord = wp.y;
        if (axis == 0) { coord = wp.x; }
        else if (axis == 2) { coord = wp.z; }
        return mix(obj.proc_a.rgb, obj.proc_b.rgb, clamp(coord + 0.5, 0.0, 1.0));
    }
    return vec3<f32>(1.0);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let obj = objects[in.obj_idx];
    let tex_sample = textureSample(base_tex, base_sampler, in.uv);
    let proc_mul = eval_proc_color(obj, in.world_pos);
    let albedo = obj.base_color.rgb * tex_sample.rgb * proc_mul;
    let alpha = obj.base_color.a * tex_sample.a;
    let metallic = obj.pbr_params.x;
    let roughness = clamp(obj.pbr_params.y, 0.04, 1.0);
    let clearcoat = obj.pbr_params.z;

    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let v = normalize(globals.cam_pos.xyz - in.world_pos);

    // Shadow projection computed outside conditional for uniform control flow
    let sc = globals.shadow_view_proj * vec4<f32>(in.world_pos + n * 0.005, 1.0);
    let sc_ndc = sc.xyz / max(sc.w, 1e-5);
    let shadow_uv = vec2<f32>(sc_ndc.x * 0.5 + 0.5, 0.5 - sc_ndc.y * 0.5);
    let shadow_depth = sc_ndc.z;
    let raw_shadow = textureSampleCompare(shadow_map, shadow_sampler, clamp(shadow_uv, vec2<f32>(0.0), vec2<f32>(1.0)), clamp(shadow_depth - 0.0015, 0.0, 1.0));
    let in_shadow_frustum = shadow_uv.x >= 0.0 && shadow_uv.x <= 1.0 && shadow_uv.y >= 0.0 && shadow_uv.y <= 1.0 && shadow_depth >= 0.0 && shadow_depth <= 1.0 && globals.misc.z > 0.5;
    let shadow_vis = select(1.0, raw_shadow, in_shadow_frustum);

    var rad = obj.emissive.rgb;
    let light_count = u32(globals.misc.y + 0.5);
    var used_dir_shadow = false;

    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let lt = lights[i];
        let kind = i32(lt.pos_or_dir.w + 0.5);
        if (kind == 0) {
            let l_dir = normalize(-lt.pos_or_dir.xyz);
            let li = lt.color_intensity.rgb * lt.color_intensity.w;
            let vis = select(1.0, shadow_vis, !used_dir_shadow);
            used_dir_shadow = true;
            rad += eval_pbr_brdf(n, v, l_dir, albedo, metallic, roughness, clearcoat) * li * vis;
        } else if (kind == 1) {
            let to_l = lt.pos_or_dir.xyz - in.world_pos;
            let dist_sq = max(dot(to_l, to_l), 1e-6);
            let l_dir = to_l / sqrt(dist_sq);
            let li = lt.color_intensity.rgb * (lt.color_intensity.w / dist_sq);
            rad += eval_pbr_brdf(n, v, l_dir, albedo, metallic, roughness, clearcoat) * li;
        } else if (kind == 2) {
            let to_l = lt.pos_or_dir.xyz - in.world_pos;
            let dist_sq = max(dot(to_l, to_l), 1e-6);
            let l_dir = to_l / sqrt(dist_sq);
            let spot_axis = normalize(lt.target_or_extra.xyz - lt.pos_or_dir.xyz);
            let cos_ang = dot(-l_dir, spot_axis);
            let falloff = clamp((cos_ang - lt.cone_params.y) / max(lt.cone_params.x - lt.cone_params.y, 1e-5), 0.0, 1.0);
            let li = lt.color_intensity.rgb * ((lt.color_intensity.w * falloff) / dist_sq);
            rad += eval_pbr_brdf(n, v, l_dir, albedo, metallic, roughness, clearcoat) * li;
        } else {
            let to_l = lt.pos_or_dir.xyz - in.world_pos;
            let dist_sq = max(dot(to_l, to_l), 1e-6);
            let l_dir = to_l / sqrt(dist_sq);
            let area_norm = normalize(lt.target_or_extra.xyz - lt.pos_or_dir.xyz);
            let cos_l = max(dot(-l_dir, area_norm), 0.0);
            let area = lt.cone_params.z * lt.cone_params.w;
            let li = lt.color_intensity.rgb * ((lt.color_intensity.w * area * cos_l) / dist_sq);
            rad += eval_pbr_brdf(n, v, l_dir, albedo, metallic, roughness, clearcoat) * li;
        }
    }

    // Approximate ambient & specular IBL from scene environment
    let refl_dir = reflect(-v, n);
    let env_diff = eval_env(n);
    let env_spec = eval_env(refl_dir);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fres = fresnel_schlick(max(dot(n, v), 0.0), f0);
    rad += albedo * (1.0 - metallic) * env_diff * 0.45 + fres * env_spec * (1.0 - roughness * 0.75) * 0.55;

    let trans = obj.pbr_params.w;
    let out_alpha = clamp(alpha * (1.0 - trans * 0.65), 0.0, 1.0);
    return vec4<f32>(max(rad, vec3<f32>(0.0)), out_alpha);
}
