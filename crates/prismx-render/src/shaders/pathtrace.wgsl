// prismx GPU Compute Monte Carlo Path Tracer (WGSL + obvhs small_bvh2_node)
// Group 0 uses 1 uniform + 7 storage buffers (strictly <= WebGPU 8 storage buffer default limit).

struct Uniforms {
    cam_pos: vec4<f32>,           // xyz = pos, w = near
    cam_forward: vec4<f32>,       // xyz = forward, w = far
    cam_right: vec4<f32>,         // xyz = right, w = tan_half_fov
    cam_up: vec4<f32>,            // xyz = up, w = aspect
    env_solid: vec4<f32>,         // rgb = color, w = env_kind (0 solid, 1 transparent, 2 gradient, 3 hdri)
    env_zenith: vec4<f32>,
    env_horizon: vec4<f32>,
    env_ground: vec4<f32>,        // rgb = ground, w = env_intensity
    misc_f: vec4<f32>,            // x = env_rot_rad, y = indirect_clamp, z = focus_dist, w = lens_radius
    dims: vec4<u32>,              // x = width, y = height, z = batch_spp, w = sample_offset
    counts: vec4<u32>,            // x = tri_count, y = light_count, z = max_bounces, w = seed_lo
    counts2: vec4<u32>,           // x = seed_hi, y = total_spp, z = write_gbuffer (0/1), w = unused
};

// Matches obvhs::bvh2::node::Bvh2Node with `small_bvh2_node` (exact 32-byte layout)
struct Bvh2Node {
    aabb_min: vec3<f32>,
    prim_count: u32,
    aabb_max: vec3<f32>,
    first_index: u32,
};

struct GpuTri {
    p0_obj: vec4<f32>,   // xyz = p0, w = bitcast<f32>(object_idx)
    p1_mat: vec4<f32>,   // xyz = p1, w = bitcast<f32>(mat_idx)
    p2_pad: vec4<f32>,   // xyz = p2
    n0_u0: vec4<f32>,    // xyz = n0, w = u0
    n1_v0: vec4<f32>,    // xyz = n1, w = v0
    n2_u1: vec4<f32>,    // xyz = n2, w = u1
    uv_tail: vec4<f32>,  // x = v1, y = u2, z = v2, w = 0
};

struct GpuMaterial {
    base_color: vec4<f32>,
    pbr0: vec4<f32>,          // x = metallic, y = roughness, z = clearcoat, w = transmission
    pbr1: vec4<f32>,          // x = ior, y = subsurface, z = sheen, w = proc_kind (0 none, 1 checker, 2 noise, 3 grad)
    emissive_scale: vec4<f32>,// xyz = emissive, w = proc_scale
    proc_a: vec4<f32>,        // rgb = color_a, w = octaves
    proc_b: vec4<f32>,        // rgb = color_b, w = axis (0=X,1=Y,2=Z)
    subsurf_col: vec4<f32>,   // rgb = subsurface_color, w = has_subsurf_col
    sheen_tint: vec4<f32>,    // rgb = sheen_tint, w = unused
};

struct GpuLight {
    pos_or_dir: vec4<f32>,
    target_or_extra: vec4<f32>,
    color_intensity: vec4<f32>,
    cone_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> bvh_nodes: array<Bvh2Node>;
@group(0) @binding(2) var<storage, read> tris: array<GpuTri>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(4) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(5) var<storage, read_write> accum_hdr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> gbuf_albedo_depth: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> gbuf_normal_id: array<vec4<f32>>;

@group(1) @binding(0) var env_tex: texture_2d<f32>;
@group(1) @binding(1) var env_sampler: sampler;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const INVALID_ID: u32 = 0xffffffffu;

// --- PCG32 RNG ---
fn rng_init(px: u32, py: u32, sample_idx: u32, seed_lo: u32, seed_hi: u32) -> u32 {
    var h = seed_lo ^ (seed_hi * 0x9e3779b9u);
    h ^= px * 0x85ebca6bu;
    h ^= py * 0xc2b2ae35u;
    h ^= sample_idx * 0x27d4eb2fu;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h | 1u;
}

fn rng_next_u32(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_f32(state: ptr<function, u32>) -> f32 {
    return f32(rng_next_u32(state) >> 8u) * (1.0 / 16777216.0);
}

// --- Procedural 3D Textures ---
fn hash3(p: vec3<i32>) -> f32 {
    var n = p.x * 15731 + p.y * 789221 + p.z * 1376312589;
    let u_n = bitcast<u32>(n);
    var m = (u_n ^ (u_n >> 13u)) * 1274126177u;
    m = m ^ (m >> 16u);
    return f32(m & 0x00ffffffu) * (1.0 / 16777216.0);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let ip = vec3<i32>(i32(fl.x), i32(fl.y), i32(fl.z));
    let f = p - fl;
    let s = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash3(ip + vec3<i32>(0, 0, 0));
    let n100 = hash3(ip + vec3<i32>(1, 0, 0));
    let n010 = hash3(ip + vec3<i32>(0, 1, 0));
    let n110 = hash3(ip + vec3<i32>(1, 1, 0));
    let n001 = hash3(ip + vec3<i32>(0, 0, 1));
    let n101 = hash3(ip + vec3<i32>(1, 0, 1));
    let n011 = hash3(ip + vec3<i32>(0, 1, 1));
    let n111 = hash3(ip + vec3<i32>(1, 1, 1));

    let x00 = mix(n000, n100, s.x);
    let x10 = mix(n010, n110, s.x);
    let x01 = mix(n001, n101, s.x);
    let x11 = mix(n011, n111, s.x);
    return mix(mix(x00, x10, s.y), mix(x01, x11, s.y), s.z);
}

fn eval_mat_albedo(mat: GpuMaterial, hit_pos: vec3<f32>) -> vec3<f32> {
    let kind = i32(mat.pbr1.w + 0.5);
    if (kind == 1) {
        let sc = max(mat.emissive_scale.w, 1e-4);
        let q = floor(hit_pos * sc + vec3<f32>(1e-4));
        let parity = (i32(q.x) + i32(q.y) + i32(q.z)) & 1;
        let pcol = select(mat.proc_b.rgb, mat.proc_a.rgb, parity == 0);
        return mat.base_color.rgb * pcol;
    } else if (kind == 2) {
        let sc = max(mat.emissive_scale.w, 1e-4);
        let octs = clamp(i32(mat.proc_a.w + 0.5), 1, 8);
        var amp = 0.5;
        var freq = sc;
        var sum = 0.0;
        var norm = 0.0;
        for (var o = 0; o < octs; o = o + 1) {
            sum += amp * value_noise_3d(hit_pos * freq);
            norm += amp;
            freq *= 2.02;
            amp *= 0.5;
        }
        let t = clamp(sum / max(norm, 1e-5), 0.0, 1.0);
        return mat.base_color.rgb * mix(mat.proc_a.rgb, mat.proc_b.rgb, t);
    } else if (kind == 3) {
        let axis = i32(mat.proc_b.w + 0.5);
        var coord = hit_pos.y;
        if (axis == 0) { coord = hit_pos.x; }
        else if (axis == 2) { coord = hit_pos.z; }
        let sc = max(mat.emissive_scale.w, 1e-4);
        let t = clamp(coord * sc + 0.5, 0.0, 1.0);
        return mat.base_color.rgb * mix(mat.proc_a.rgb, mat.proc_b.rgb, t);
    }
    return mat.base_color.rgb;
}

// --- Environment ---
fn eval_environment(dir_in: vec3<f32>) -> vec4<f32> {
    let d = normalize(dir_in);
    let kind = i32(u.env_solid.w + 0.5);
    let phi = atan2(d.z, d.x) + u.misc_f.x;
    let eu = ((phi % TAU) + TAU) % TAU / TAU;
    let ev = acos(clamp(d.y, -1.0, 1.0)) / PI;
    let hdri_rgb = textureSampleLevel(env_tex, env_sampler, vec2<f32>(eu, ev), 0.0).rgb * u.env_ground.w;

    if (kind == 0) {
        return vec4<f32>(u.env_solid.rgb, 1.0);
    } else if (kind == 1) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    } else if (kind == 2) {
        let y = clamp(d.y, -1.0, 1.0);
        if (y >= 0.0) {
            let t = pow(y, 0.6);
            return vec4<f32>(mix(u.env_horizon.rgb, u.env_zenith.rgb, t), 1.0);
        } else {
            let t = pow(-y, 0.5);
            return vec4<f32>(mix(u.env_horizon.rgb, u.env_ground.rgb, t), 1.0);
        }
    } else {
        return vec4<f32>(hdri_rgb, 1.0);
    }
}

// --- Ray Traversal (obvhs small_bvh2_node) ---
struct HitRecord {
    t: f32,
    tri_idx: u32,
    u: f32,
    v: f32,
};

fn safe_inv_dir(d: vec3<f32>) -> vec3<f32> {
    let eps = 1e-8;
    return vec3<f32>(
        select(1.0 / d.x, select(-1e8, 1e8, d.x >= 0.0), abs(d.x) < eps),
        select(1.0 / d.y, select(-1e8, 1e8, d.y >= 0.0), abs(d.y) < eps),
        select(1.0 / d.z, select(-1e8, 1e8, d.z >= 0.0), abs(d.z) < eps),
    );
}

fn intersect_aabb(bmin: vec3<f32>, bmax: vec3<f32>, ro: vec3<f32>, inv_d: vec3<f32>, rmin: f32, rmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let ts = min(t0, t1);
    let tb = max(t0, t1);
    let tmin = max(rmin, max(ts.x, max(ts.y, ts.z)));
    let tmax = min(rmax, min(tb.x, min(tb.y, tb.z)));
    return select(1e30, max(tmin, 0.0), tmin <= tmax);
}

fn intersect_tri(tri_idx: u32, ro: vec3<f32>, rd: vec3<f32>, rmin: f32, rmax: f32) -> vec3<f32> {
    // Returns (t, bary_u, bary_v); t = 1e30 on miss
    let tri = tris[tri_idx];
    let v0 = tri.p0_obj.xyz;
    let e1 = tri.p1_mat.xyz - v0;
    let e2 = tri.p2_pad.xyz - v0;
    let h = cross(rd, e2);
    let a = dot(e1, h);
    if (abs(a) < 1e-9) {
        return vec3<f32>(1e30, 0.0, 0.0);
    }
    let f = 1.0 / a;
    let s = ro - v0;
    let bu = f * dot(s, h);
    if (bu < 0.0 || bu > 1.0) {
        return vec3<f32>(1e30, 0.0, 0.0);
    }
    let q = cross(s, e1);
    let bv = f * dot(rd, q);
    if (bv < 0.0 || bu + bv > 1.0) {
        return vec3<f32>(1e30, 0.0, 0.0);
    }
    let t = f * dot(e2, q);
    if (t >= rmin && t <= rmax) {
        return vec3<f32>(t, bu, bv);
    }
    return vec3<f32>(1e30, 0.0, 0.0);
}

fn trace_closest(ro: vec3<f32>, rd: vec3<f32>, rmin: f32, rmax_in: f32) -> HitRecord {
    var rec: HitRecord;
    rec.t = rmax_in;
    rec.tri_idx = INVALID_ID;
    rec.u = 0.0;
    rec.v = 0.0;
    if (u.counts.x == 0u) {
        return rec;
    }

    let inv_d = safe_inv_dir(rd);
    let root = bvh_nodes[0];
    if (intersect_aabb(root.aabb_min, root.aabb_max, ro, inv_d, rmin, rec.t) >= rec.t) {
        return rec;
    }
    if (root.prim_count > 0u) {
        let end = root.first_index + root.prim_count;
        for (var i = root.first_index; i < end; i = i + 1u) {
            let res = intersect_tri(i, ro, rd, rmin, rec.t);
            if (res.x < rec.t) {
                rec.t = res.x;
                rec.u = res.y;
                rec.v = res.z;
                rec.tri_idx = i;
            }
        }
        return rec;
    }

    var stack: array<u32, 64>;
    var sp: i32 = 0;
    var curr = root.first_index;

    for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
        var left = bvh_nodes[curr];
        var right = bvh_nodes[curr + 1u];
        var lt = intersect_aabb(left.aabb_min, left.aabb_max, ro, inv_d, rmin, rec.t);
        var rt = intersect_aabb(right.aabb_min, right.aabb_max, ro, inv_d, rmin, rec.t);

        if (lt > rt) {
            let tmp_t = lt; lt = rt; rt = tmp_t;
            let tmp_n = left; left = right; right = tmp_n;
        }

        let hit_left = lt < rec.t;
        var go_left = false;
        if (hit_left) {
            if (left.prim_count > 0u) {
                let end = left.first_index + left.prim_count;
                for (var i = left.first_index; i < end; i = i + 1u) {
                    let res = intersect_tri(i, ro, rd, rmin, rec.t);
                    if (res.x < rec.t) {
                        rec.t = res.x;
                        rec.u = res.y;
                        rec.v = res.z;
                        rec.tri_idx = i;
                    }
                }
            } else {
                go_left = true;
            }
        }

        let hit_right = rt < rec.t;
        var go_right = false;
        if (hit_right) {
            if (right.prim_count > 0u) {
                let end = right.first_index + right.prim_count;
                for (var i = right.first_index; i < end; i = i + 1u) {
                    let res = intersect_tri(i, ro, rd, rmin, rec.t);
                    if (res.x < rec.t) {
                        rec.t = res.x;
                        rec.u = res.y;
                        rec.v = res.z;
                        rec.tri_idx = i;
                    }
                }
            } else {
                go_right = true;
            }
        }

        if (go_left && go_right) {
            curr = left.first_index;
            if (sp < 64) {
                stack[sp] = right.first_index;
                sp = sp + 1;
            }
        } else if (go_left) {
            curr = left.first_index;
        } else if (go_right) {
            curr = right.first_index;
        } else {
            if (sp <= 0) {
                break;
            }
            sp = sp - 1;
            curr = stack[sp];
        }
    }
    return rec;
}

fn trace_any(ro: vec3<f32>, rd: vec3<f32>, rmin: f32, rmax: f32) -> bool {
    if (u.counts.x == 0u) {
        return false;
    }
    let inv_d = safe_inv_dir(rd);
    let root = bvh_nodes[0];
    if (intersect_aabb(root.aabb_min, root.aabb_max, ro, inv_d, rmin, rmax) >= rmax) {
        return false;
    }
    if (root.prim_count > 0u) {
        let end = root.first_index + root.prim_count;
        for (var i = root.first_index; i < end; i = i + 1u) {
            if (intersect_tri(i, ro, rd, rmin, rmax).x < rmax) {
                return true;
            }
        }
        return false;
    }

    var stack: array<u32, 64>;
    var sp: i32 = 0;
    var curr = root.first_index;
    for (var guard: u32 = 0u; guard < 4096u; guard = guard + 1u) {
        let left = bvh_nodes[curr];
        let right = bvh_nodes[curr + 1u];
        let lt = intersect_aabb(left.aabb_min, left.aabb_max, ro, inv_d, rmin, rmax);
        let rt = intersect_aabb(right.aabb_min, right.aabb_max, ro, inv_d, rmin, rmax);

        var go_left = false;
        if (lt < rmax) {
            if (left.prim_count > 0u) {
                let end = left.first_index + left.prim_count;
                for (var i = left.first_index; i < end; i = i + 1u) {
                    if (intersect_tri(i, ro, rd, rmin, rmax).x < rmax) {
                        return true;
                    }
                }
            } else {
                go_left = true;
            }
        }

        var go_right = false;
        if (rt < rmax) {
            if (right.prim_count > 0u) {
                let end = right.first_index + right.prim_count;
                for (var i = right.first_index; i < end; i = i + 1u) {
                    if (intersect_tri(i, ro, rd, rmin, rmax).x < rmax) {
                        return true;
                    }
                }
            } else {
                go_right = true;
            }
        }

        if (go_left && go_right) {
            curr = left.first_index;
            if (sp < 64) {
                stack[sp] = right.first_index;
                sp = sp + 1;
            }
        } else if (go_left) {
            curr = left.first_index;
        } else if (go_right) {
            curr = right.first_index;
        } else {
            if (sp <= 0) {
                break;
            }
            sp = sp - 1;
            curr = stack[sp];
        }
    }
    return false;
}

// --- PBR + Sampling ---
fn build_onb_t(n: vec3<f32>) -> vec3<f32> {
    let sign_z = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign_z + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + sign_z * n.x * n.x * a, sign_z * b, -sign_z * n.x);
}

fn build_onb_b(n: vec3<f32>) -> vec3<f32> {
    let sign_z = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign_z + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(b, sign_z + n.y * n.y * a, -n.y);
}

fn cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(max(u1, 0.0));
    let phi = TAU * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    let t = build_onb_t(n);
    let b = build_onb_b(n);
    return normalize(t * x + b * y + n * z);
}

fn ggx_sample_half(n: vec3<f32>, roughness: f32, u1: f32, u2: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let a2 = a * a;
    let phi = TAU * u1;
    let cos_theta = sqrt(clamp((1.0 - u2) / max(1.0 + (a2 - 1.0) * u2, 1e-5), 0.0, 1.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let t = build_onb_t(n);
    let b = build_onb_b(n);
    return normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + n * cos_theta);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let r0 = pow((1.0 - eta) / (1.0 + eta), 2.0);
    return r0 + (1.0 - r0) * pow(1.0 - clamp(abs(cos_i), 0.0, 1.0), 5.0);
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

fn eval_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    mat: GpuMaterial
) -> vec3<f32> {
    let n_dot_l = dot(n, l);
    let n_dot_v = max(dot(n, v), 1e-4);
    let metallic = clamp(mat.pbr0.x, 0.0, 1.0);
    let roughness = clamp(mat.pbr0.y, 0.04, 1.0);
    let clearcoat = clamp(mat.pbr0.z, 0.0, 1.0);
    let subsurface = clamp(mat.pbr1.y, 0.0, 1.0);
    let sheen = clamp(mat.pbr1.z, 0.0, 1.0);

    var total = vec3<f32>(0.0);
    if (n_dot_l > 0.0) {
        let h = normalize(v + l);
        let n_dot_h = max(dot(n, h), 0.0);
        let v_dot_h = max(dot(v, h), 0.0);
        let f0 = mix(vec3<f32>(0.04), albedo, metallic);
        let f = fresnel_schlick(v_dot_h, f0);
        let d = d_ggx(n_dot_h, roughness);
        let g = g_smith(n_dot_v, n_dot_l, roughness);
        let spec = (d * g * f) / max(4.0 * n_dot_v * n_dot_l, 1e-4);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
        let diff = kd * (1.0 - subsurface * 0.65) * albedo / PI;
        total += (diff + spec) * n_dot_l;

        if (clearcoat > 0.0) {
            let fc = fresnel_schlick(v_dot_h, vec3<f32>(0.04)).x;
            let dc = d_ggx(n_dot_h, 0.08);
            let gc = g_smith(n_dot_v, n_dot_l, 0.08);
            total += vec3<f32>(clearcoat * (dc * gc * fc) / max(4.0 * n_dot_v * n_dot_l, 1e-4)) * n_dot_l;
        }
        if (sheen > 0.0) {
            let grazing = pow(1.0 - n_dot_v, 3.0);
            total += mat.sheen_tint.rgb * (sheen * grazing / PI) * n_dot_l;
        }
    }

    // Wrap-diffuse subsurface term (handles terminator wrap across thin silhouettes)
    if (subsurface > 0.0) {
        let wrap = 0.5;
        let wrap_nl = max((n_dot_l + wrap) / (1.0 + wrap), 0.0);
        let s_col = select(albedo, mat.subsurf_col.rgb, mat.subsurf_col.w > 0.5);
        total += s_col * (subsurface * 0.65 * wrap_nl / PI);
    }

    return total;
}

fn eval_direct_lights(
    hit_pos: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    mat: GpuMaterial,
    rng: ptr<function, u32>
) -> vec3<f32> {
    var rad = vec3<f32>(0.0);
    let origin = hit_pos + n * 1e-4;
    let lc = u.counts.y;
    for (var i: u32 = 0u; i < lc; i = i + 1u) {
        let lt = lights[i];
        let kind = i32(lt.pos_or_dir.w + 0.5);
        if (kind == 0) {
            let l_dir = normalize(-lt.pos_or_dir.xyz);
            if (!trace_any(origin, l_dir, 1e-4, 1e5)) {
                let li = lt.color_intensity.rgb * lt.color_intensity.w;
                rad += eval_brdf(n, v, l_dir, albedo, mat) * li;
            }
        } else if (kind == 1) {
            let to_l = lt.pos_or_dir.xyz - hit_pos;
            let dist_sq = dot(to_l, to_l);
            if (dist_sq > 1e-6) {
                let dist = sqrt(dist_sq);
                let l_dir = to_l / dist;
                if (!trace_any(origin, l_dir, 1e-4, dist - 1e-4)) {
                    let li = lt.color_intensity.rgb * (lt.color_intensity.w / dist_sq);
                    rad += eval_brdf(n, v, l_dir, albedo, mat) * li;
                }
            }
        } else if (kind == 2) {
            let to_l = lt.pos_or_dir.xyz - hit_pos;
            let dist_sq = dot(to_l, to_l);
            if (dist_sq > 1e-6) {
                let dist = sqrt(dist_sq);
                let l_dir = to_l / dist;
                let axis = normalize(lt.target_or_extra.xyz - lt.pos_or_dir.xyz);
                let cos_ang = dot(-l_dir, axis);
                let falloff = clamp((cos_ang - lt.cone_params.y) / max(lt.cone_params.x - lt.cone_params.y, 1e-5), 0.0, 1.0);
                if (falloff > 0.0 && !trace_any(origin, l_dir, 1e-4, dist - 1e-4)) {
                    let li = lt.color_intensity.rgb * ((lt.color_intensity.w * falloff) / dist_sq);
                    rad += eval_brdf(n, v, l_dir, albedo, mat) * li;
                }
            }
        } else {
            let center = lt.pos_or_dir.xyz;
            let area_n = normalize(lt.target_or_extra.xyz - center);
            let up_hint = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(area_n.y) < 0.95);
            let tangent = normalize(cross(area_n, up_hint));
            let bitangent = normalize(cross(tangent, area_n));
            let u_off = (rng_f32(rng) - 0.5) * lt.cone_params.z;
            let v_off = (rng_f32(rng) - 0.5) * lt.cone_params.w;
            let spt = center + tangent * u_off + bitangent * v_off;
            let to_l = spt - hit_pos;
            let dist_sq = dot(to_l, to_l);
            if (dist_sq > 1e-6) {
                let dist = sqrt(dist_sq);
                let l_dir = to_l / dist;
                let cos_l = dot(-l_dir, area_n);
                if (cos_l > 0.0 && !trace_any(origin, l_dir, 1e-4, dist - 1e-4)) {
                    let area = lt.cone_params.z * lt.cone_params.w;
                    let li = lt.color_intensity.rgb * ((lt.color_intensity.w * area * cos_l) / dist_sq);
                    rad += eval_brdf(n, v, l_dir, albedo, mat) * li;
                }
            }
        }
    }
    return rad;
}

fn sanitize_contrib(c_in: vec3<f32>, bounce: u32) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let iclamp = u.misc_f.y;
    if (bounce == 0u || iclamp <= 0.0) {
        return c;
    }
    let m = max(c.r, max(c.g, c.b));
    if (m > iclamp) {
        return c * (iclamp / m);
    }
    return c;
}

fn sample_concentric_disk(u1: f32, u2: f32) -> vec2<f32> {
    let sx = 2.0 * u1 - 1.0;
    let sy = 2.0 * u2 - 1.0;
    if (abs(sx) < 1e-6 && abs(sy) < 1e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    var r: f32;
    var theta: f32;
    if (abs(sx) > abs(sy)) {
        r = sx;
        theta = (PI * 0.25) * (sy / sx);
    } else {
        r = sy;
        theta = (PI * 0.5) - (PI * 0.25) * (sx / sy);
    }
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px_idx = gid.y * w + gid.x;
    let batch_spp = u.dims.z;
    let sample_offset = u.dims.w;
    let total_spp = max(u.counts2.y, 1u);
    let max_bounces = max(u.counts.z, 1u);

    var acc = select(accum_hdr[px_idx], vec4<f32>(0.0), sample_offset == 0u);

    for (var s: u32 = 0u; s < batch_spp; s = s + 1u) {
        let sample_id = sample_offset + s;
        var rng = rng_init(gid.x, gid.y, sample_id, u.counts.w, u.counts2.x);
        let jx = select(0.5, rng_f32(&rng), total_spp > 1u);
        let jy = select(0.5, rng_f32(&rng), total_spp > 1u);
        let su = ((f32(gid.x) + jx) / f32(w)) * 2.0 - 1.0;
        let sv = 1.0 - ((f32(gid.y) + jy) / f32(h)) * 2.0;

        var ro = u.cam_pos.xyz;
        var rd = normalize(
            u.cam_forward.xyz
            + u.cam_right.xyz * (su * u.cam_right.w * u.cam_up.w)
            + u.cam_up.xyz * (sv * u.cam_right.w)
        );
        if (u.misc_f.w > 0.0) {
            let disk = sample_concentric_disk(rng_f32(&rng), rng_f32(&rng));
            let plane_t = u.misc_f.z / max(dot(rd, u.cam_forward.xyz), 1e-4);
            let p_focus = ro + rd * plane_t;
            ro = ro + u.cam_right.xyz * (disk.x * u.misc_f.w) + u.cam_up.xyz * (disk.y * u.misc_f.w);
            rd = normalize(p_focus - ro);
        }

        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var primary_alpha = 1.0;

        for (var bounce: u32 = 0u; bounce < max_bounces; bounce = bounce + 1u) {
            let rmin = select(1e-4, u.cam_pos.w, bounce == 0u);
            let rmax = select(1e5, u.cam_forward.w, bounce == 0u);
            let rec = trace_closest(ro, rd, rmin, rmax);

            if (rec.tri_idx == INVALID_ID) {
                let env_v = eval_environment(rd);
                if (bounce == 0u) {
                    primary_alpha = env_v.w;
                    if (s == 0u && sample_offset == 0u && u.counts2.z > 0u) {
                        gbuf_albedo_depth[px_idx] = vec4<f32>(env_v.rgb, rmax);
                        gbuf_normal_id[px_idx] = vec4<f32>(0.0, 0.0, 0.0, bitcast<f32>(INVALID_ID));
                    }
                }
                rad += sanitize_contrib(throughput * env_v.rgb, bounce);
                break;
            }

            let tri = tris[rec.tri_idx];
            let obj_idx = bitcast<u32>(tri.p0_obj.w);
            let mat_idx = bitcast<u32>(tri.p1_mat.w);
            let mat = materials[mat_idx];

            let hit_pos = ro + rd * rec.t;
            let e1 = tri.p1_mat.xyz - tri.p0_obj.xyz;
            let e2 = tri.p2_pad.xyz - tri.p0_obj.xyz;
            let geom_n = normalize(cross(e1, e2));

            let w_bary = max(1.0 - rec.u - rec.v, 0.0);
            var shading_n = normalize(tri.n0_u0.xyz * w_bary + tri.n1_v0.xyz * rec.u + tri.n2_u1.xyz * rec.v);
            if (dot(shading_n, shading_n) < 1e-6) {
                shading_n = geom_n;
            }
            let front_face = dot(rd, geom_n) < 0.0;
            if (!front_face) {
                shading_n = -shading_n;
            }
            let geom_oriented = select(-geom_n, geom_n, front_face);

            let albedo = eval_mat_albedo(mat, hit_pos);

            if (bounce == 0u) {
                primary_alpha = mat.base_color.a;
                if (s == 0u && sample_offset == 0u && u.counts2.z > 0u) {
                    gbuf_albedo_depth[px_idx] = vec4<f32>(albedo, rec.t);
                    gbuf_normal_id[px_idx] = vec4<f32>(shading_n, bitcast<f32>(obj_idx));
                }
            }

            let emit = mat.emissive_scale.rgb;
            if (dot(emit, emit) > 0.0) {
                rad += sanitize_contrib(throughput * emit, bounce);
            }

            let v = -rd;
            let trans = clamp(mat.pbr0.w, 0.0, 1.0);
            if (trans > 0.01 && rng_f32(&rng) < trans) {
                let ior = max(mat.pbr1.x, 1.0);
                let eta = select(ior, 1.0 / ior, front_face);
                let cos_theta = clamp(dot(v, shading_n), -1.0, 1.0);
                let f_dielec = fresnel_dielectric(cos_theta, eta);
                let sin2_t = eta * eta * (1.0 - cos_theta * cos_theta);
                let rough = clamp(mat.pbr0.y, 0.04, 1.0);
                let h_nrm = select(shading_n, ggx_sample_half(shading_n, rough, rng_f32(&rng), rng_f32(&rng)), rough > 0.05);

                if (sin2_t > 1.0 || rng_f32(&rng) < f_dielec) {
                    rd = normalize(reflect(rd, h_nrm));
                    ro = hit_pos + geom_oriented * 1e-4;
                } else {
                    let cos_i = clamp(dot(-rd, h_nrm), 0.0, 1.0);
                    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
                    let cos_t = sqrt(max(1.0 - eta * eta * sin2_i, 0.0));
                    rd = normalize(eta * rd + (eta * cos_i - cos_t) * h_nrm);
                    ro = hit_pos - geom_oriented * 1e-4;
                    throughput *= albedo;
                }
                continue;
            }

            // Direct NEE
            let direct = eval_direct_lights(hit_pos, shading_n, v, albedo, mat, &rng);
            rad += sanitize_contrib(throughput * direct, bounce);

            // Indirect sample
            let metallic = clamp(mat.pbr0.x, 0.0, 1.0);
            let rough = clamp(mat.pbr0.y, 0.04, 1.0);
            let spec_prob = clamp(0.15 + 0.85 * metallic, 0.15, 0.95);
            if (rng_f32(&rng) < spec_prob) {
                let h_nrm = ggx_sample_half(shading_n, rough, rng_f32(&rng), rng_f32(&rng));
                let new_dir = normalize(reflect(rd, h_nrm));
                let n_dot_l = dot(shading_n, new_dir);
                if (n_dot_l <= 0.0) {
                    break;
                }
                let n_dot_v = max(dot(shading_n, v), 1e-4);
                let n_dot_h = max(dot(shading_n, h_nrm), 1e-4);
                let v_dot_h = max(dot(v, h_nrm), 1e-4);
                let f0 = mix(vec3<f32>(0.04), albedo, metallic);
                let f = fresnel_schlick(v_dot_h, f0);
                let g = g_smith(n_dot_v, n_dot_l, rough);
                throughput *= (f * g * v_dot_h) / max(n_dot_v * n_dot_h * spec_prob, 1e-4);
                rd = new_dir;
            } else {
                let new_dir = cosine_hemisphere(shading_n, rng_f32(&rng), rng_f32(&rng));
                let kd = max(1.0 - metallic, 0.0) / max(1.0 - spec_prob, 1e-4);
                throughput *= albedo * kd;
                rd = new_dir;
            }
            ro = hit_pos + geom_oriented * 1e-4;

            if (bounce >= 3u) {
                let p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
                if (rng_f32(&rng) > p) {
                    break;
                }
                throughput /= p;
            }
        }

        acc += vec4<f32>(rad, primary_alpha);
    }

    if (sample_offset + batch_spp >= total_spp) {
        acc /= f32(total_spp);
    }
    accum_hdr[px_idx] = acc;
}
