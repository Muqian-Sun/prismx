use crate::probe::RenderError;
use crate::tonemap::sanitize_rgb;
use glam::{Mat3, Vec3};
use prismx_geom::{load_env_map, EnvMap, LoadedTexture, ResolvedObject, SceneBvh, SessionAssetCache};
use prismx_ir::{
    AlignAxis, CameraSpec, EnvironmentSpec, LightSpec, MaterialSpec, ProceduralTextureSpec,
    RenderEngine, SceneDocument,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct HdrFrameBuffer {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<[f32; 4]>,
    pub albedo: Option<Vec<[f32; 3]>>,
    pub normal: Option<Vec<[f32; 3]>>,
    pub depth: Option<Vec<f32>>,
    pub object_ids: Option<Vec<u32>>,
    pub shadow_catcher: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub(crate) struct RenderMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub ior: f32,
    pub transmission: f32,
    pub clearcoat: f32,
    pub subsurface: f32,
    pub subsurface_color: Option<[f32; 3]>,
    pub sheen: f32,
    pub sheen_tint: [f32; 3],
    pub texture: Option<Arc<LoadedTexture>>,
    pub procedural: Option<ProceduralTextureSpec>,
}

impl Default for RenderMaterial {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0, 0.0, 0.0],
            ior: 1.5,
            transmission: 0.0,
            clearcoat: 0.0,
            subsurface: 0.0,
            subsurface_color: None,
            sheen: 0.0,
            sheen_tint: [1.0, 1.0, 1.0],
            texture: None,
            procedural: None,
        }
    }
}

#[inline]
fn hash3_noise(ix: i32, iy: i32, iz: i32) -> f32 {
    let n = ix
        .wrapping_mul(15731)
        .wrapping_add(iy.wrapping_mul(789221))
        .wrapping_add(iz.wrapping_mul(1376312589));
    let u_n = n as u32;
    let m = (u_n ^ (u_n >> 13)).wrapping_mul(1274126177);
    let m = m ^ (m >> 16);
    (m & 0x00ff_ffff) as f32 * (1.0 / 16777216.0)
}

fn value_noise_3d(p: Vec3) -> f32 {
    let fl = p.floor();
    let ix = fl.x as i32;
    let iy = fl.y as i32;
    let iz = fl.z as i32;
    let f = p - fl;
    let s = f * f * (Vec3::splat(3.0) - 2.0 * f);

    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(hash3_noise(ix, iy, iz), hash3_noise(ix + 1, iy, iz), s.x);
    let x10 = lerp(hash3_noise(ix, iy + 1, iz), hash3_noise(ix + 1, iy + 1, iz), s.x);
    let x01 = lerp(hash3_noise(ix, iy, iz + 1), hash3_noise(ix + 1, iy, iz + 1), s.x);
    let x11 = lerp(hash3_noise(ix, iy + 1, iz + 1), hash3_noise(ix + 1, iy + 1, iz + 1), s.x);
    let y0 = lerp(x00, x10, s.y);
    let y1 = lerp(x01, x11, s.y);
    lerp(y0, y1, s.z)
}

pub(crate) fn eval_procedural_color(spec: &ProceduralTextureSpec, world_pos: Vec3) -> [f32; 3] {
    match spec {
        ProceduralTextureSpec::Checker {
            color_a,
            color_b,
            scale,
        } => {
            let s = (*scale).max(1e-4);
            let q = (world_pos * s + Vec3::splat(1e-4)).floor();
            let parity = ((q.x as i32).wrapping_add(q.y as i32).wrapping_add(q.z as i32)) & 1;
            if parity == 0 {
                *color_a
            } else {
                *color_b
            }
        }
        ProceduralTextureSpec::Noise {
            color_a,
            color_b,
            scale,
            octaves,
        } => {
            let mut freq = (*scale).max(1e-4);
            let mut amp = 0.5f32;
            let mut sum = 0.0f32;
            let mut norm = 0.0f32;
            for _ in 0..(*octaves).clamp(1, 8) {
                sum += amp * value_noise_3d(world_pos * freq);
                norm += amp;
                freq *= 2.02;
                amp *= 0.5;
            }
            let t = (sum / norm.max(1e-5)).clamp(0.0, 1.0);
            [
                color_a[0] + (color_b[0] - color_a[0]) * t,
                color_a[1] + (color_b[1] - color_a[1]) * t,
                color_a[2] + (color_b[2] - color_a[2]) * t,
            ]
        }
        ProceduralTextureSpec::Gradient {
            color_a,
            color_b,
            axis,
        } => {
            let coord = match axis {
                AlignAxis::X => world_pos.x,
                AlignAxis::Y => world_pos.y,
                AlignAxis::Z => world_pos.z,
            };
            let t = (coord + 0.5).clamp(0.0, 1.0);
            [
                color_a[0] + (color_b[0] - color_a[0]) * t,
                color_a[1] + (color_b[1] - color_a[1]) * t,
                color_a[2] + (color_b[2] - color_a[2]) * t,
            ]
        }
    }
}

pub(crate) fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl RenderMaterial {
    pub fn sample_albedo(&self, uv: [f32; 2]) -> ([f32; 3], f32) {
        let mut color = [self.base_color[0], self.base_color[1], self.base_color[2]];
        let mut alpha = self.base_color[3];
        if let Some(tex) = &self.texture {
            if tex.width > 0 && tex.height > 0 && !tex.rgba8.is_empty() {
                let u = uv[0].rem_euclid(1.0);
                let v = uv[1].rem_euclid(1.0);
                let fx = u * (tex.width as f32 - 1.0);
                let fy = v * (tex.height as f32 - 1.0);
                let x0 = (fx.floor() as u32).min(tex.width - 1);
                let y0 = (fy.floor() as u32).min(tex.height - 1);
                let x1 = (x0 + 1).min(tex.width - 1);
                let y1 = (y0 + 1).min(tex.height - 1);
                let tx = fx - x0 as f32;
                let ty = fy - y0 as f32;

                let sample_px = |px: u32, py: u32| -> [f32; 4] {
                    let i = ((py * tex.width + px) * 4) as usize;
                    [
                        srgb_u8_to_linear(tex.rgba8[i]),
                        srgb_u8_to_linear(tex.rgba8[i + 1]),
                        srgb_u8_to_linear(tex.rgba8[i + 2]),
                        tex.rgba8[i + 3] as f32 / 255.0,
                    ]
                };
                let c00 = sample_px(x0, y0);
                let c10 = sample_px(x1, y0);
                let c01 = sample_px(x0, y1);
                let c11 = sample_px(x1, y1);
                for k in 0..3 {
                    let a = c00[k] * (1.0 - tx) + c10[k] * tx;
                    let b = c01[k] * (1.0 - tx) + c11[k] * tx;
                    color[k] *= a * (1.0 - ty) + b * ty;
                }
                let aa = c00[3] * (1.0 - tx) + c10[3] * tx;
                let ba = c01[3] * (1.0 - tx) + c11[3] * tx;
                alpha *= aa * (1.0 - ty) + ba * ty;
            }
        }
        (color, alpha)
    }
}

pub(crate) fn load_texture_file(path: &str) -> Result<Arc<LoadedTexture>, RenderError> {
    let img = image::open(path)
        .map_err(|e| RenderError::InvalidParam(format!("failed loading texture '{path}': {e}")))?
        .to_rgba8();
    let (width, height) = img.dimensions();
    Ok(Arc::new(LoadedTexture {
        width,
        height,
        rgba8: img.into_raw(),
    }))
}

pub(crate) fn build_material_table(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
) -> Result<(Vec<RenderMaterial>, Vec<u32>, BTreeMap<String, u32>), RenderError> {
    let mut table = vec![RenderMaterial::default()]; // index 0 = default material
    let mut mat_map: BTreeMap<String, u32> = BTreeMap::new();
    let mut tex_cache: HashMap<String, Arc<LoadedTexture>> = HashMap::new();

    for (name, spec) in &scene.materials {
        let texture = if let Some(tex_path) = &spec.base_color_texture {
            if let Some(cached) = tex_cache.get(tex_path) {
                Some(Arc::clone(cached))
            } else {
                let loaded = load_texture_file(tex_path)?;
                tex_cache.insert(tex_path.clone(), Arc::clone(&loaded));
                Some(loaded)
            }
        } else {
            None
        };
        let idx = table.len() as u32;
        table.push(spec_to_render_mat(spec, texture));
        mat_map.insert(name.clone(), idx);
    }

    // Per-object resolved material index (assigns embedded glTF/OBJ material if object has no scene material override)
    let mut object_mat_indices = vec![0u32; objects.len()];
    for obj in objects {
        if let Some(name) = &obj.material_name {
            if let Some(&idx) = mat_map.get(name) {
                object_mat_indices[obj.index] = idx;
                continue;
            }
        }
        if let Some(lm) = &obj.loaded_material {
            let key = format!("__asset_{}", obj.index);
            let idx = table.len() as u32;
            table.push(RenderMaterial {
                base_color: lm.base_color,
                metallic: lm.metallic,
                roughness: lm.roughness.clamp(0.04, 1.0),
                emissive: lm.emissive,
                ior: lm.ior.max(1.0),
                transmission: lm.transmission.clamp(0.0, 1.0),
                clearcoat: 0.0,
                subsurface: 0.0,
                subsurface_color: None,
                sheen: 0.0,
                sheen_tint: [1.0, 1.0, 1.0],
                texture: lm.base_color_texture.clone().map(Arc::new),
                procedural: None,
            });
            mat_map.insert(key, idx);
            object_mat_indices[obj.index] = idx;
        }
    }

    Ok((table, object_mat_indices, mat_map))
}

fn spec_to_render_mat(spec: &MaterialSpec, texture: Option<Arc<LoadedTexture>>) -> RenderMaterial {
    RenderMaterial {
        base_color: spec.base_color,
        metallic: spec.metallic.clamp(0.0, 1.0),
        roughness: spec.roughness.clamp(0.04, 1.0),
        emissive: spec.emissive,
        ior: spec.ior.max(1.0),
        transmission: spec.transmission.clamp(0.0, 1.0),
        clearcoat: spec.clearcoat.clamp(0.0, 1.0),
        subsurface: spec.subsurface.clamp(0.0, 1.0),
        subsurface_color: spec.subsurface_color,
        sheen: spec.sheen.clamp(0.0, 1.0),
        sheen_tint: spec.sheen_tint,
        texture,
        procedural: spec.procedural_texture.clone(),
    }
}

pub(crate) fn resolve_scene_env(
    scene: &SceneDocument,
    cache: Option<&mut SessionAssetCache>,
) -> Result<Option<Arc<EnvMap>>, RenderError> {
    if let EnvironmentSpec::Hdri { path, .. } = &scene.environment {
        Ok(Some(load_env_map(path, cache)?))
    } else {
        Ok(None)
    }
}

fn eval_environment(spec: &EnvironmentSpec, env_map: Option<&EnvMap>, dir: Vec3) -> ([f32; 3], f32) {
    let d = dir.normalize_or_zero();
    match spec {
        EnvironmentSpec::Solid { color } => (*color, 1.0),
        EnvironmentSpec::Transparent => ([0.0, 0.0, 0.0], 0.0),
        EnvironmentSpec::Gradient {
            zenith,
            horizon,
            ground,
        } => {
            let y = d.y.clamp(-1.0, 1.0);
            let rgb = if y >= 0.0 {
                let t = y.powf(0.6);
                [
                    horizon[0] * (1.0 - t) + zenith[0] * t,
                    horizon[1] * (1.0 - t) + zenith[1] * t,
                    horizon[2] * (1.0 - t) + zenith[2] * t,
                ]
            } else {
                let t = (-y).powf(0.5);
                [
                    horizon[0] * (1.0 - t) + ground[0] * t,
                    horizon[1] * (1.0 - t) + ground[1] * t,
                    horizon[2] * (1.0 - t) + ground[2] * t,
                ]
            };
            (rgb, 1.0)
        }
        EnvironmentSpec::Hdri {
            intensity,
            rotation_deg,
            ..
        } => {
            if let Some(em) = env_map {
                let c = em.sample_dir(d.to_array(), rotation_deg.to_radians());
                ([c[0] * intensity, c[1] * intensity, c[2] * intensity], 1.0)
            } else {
                ([0.0, 0.0, 0.0], 1.0)
            }
        }
    }
}

// Deterministic PCG32 PRNG
#[derive(Clone, Copy)]
struct Rng {
    state: u64,
}

impl Rng {
    fn from_pixel(seed: u64, x: u32, y: u32, sample: u32) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        s ^= (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s ^= (y as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        s ^= (sample as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let mut rng = Self { state: s | 1 };
        let _ = rng.next_u32();
        rng
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16777216.0)
    }
}

fn build_onb(n: Vec3) -> (Vec3, Vec3) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bitan = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bitan)
}

fn cosine_hemisphere(n: Vec3, u1: f32, u2: f32) -> Vec3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = build_onb(n);
    (t * x + b * y + n * z).normalize()
}

fn ggx_sample_half(n: Vec3, roughness: f32, u1: f32, u2: f32) -> Vec3 {
    let a = roughness * roughness;
    let a2 = a * a;
    let phi = 2.0 * PI * u1;
    let cos_theta = ((1.0 - u2) / (1.0 + (a2 - 1.0) * u2)).clamp(0.0, 1.0).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let (t, b) = build_onb(n);
    (t * (phi.cos() * sin_theta) + b * (phi.sin() * sin_theta) + n * cos_theta).normalize()
}

fn fresnel_schlick(cos_theta: f32, f0: Vec3) -> Vec3 {
    let c = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    f0 + (Vec3::ONE - f0) * c
}

fn fresnel_dielectric(cos_i: f32, eta_i_over_t: f32) -> f32 {
    let r0 = ((1.0 - eta_i_over_t) / (1.0 + eta_i_over_t)).powi(2);
    r0 + (1.0 - r0) * (1.0 - cos_i.abs().clamp(0.0, 1.0)).powi(5)
}

fn d_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d).max(1e-7)
}

fn g_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-5);
    let gl = n_dot_l / (n_dot_l * (1.0 - k) + k).max(1e-5);
    gv * gl
}

fn eval_pbr_brdf(
    n: Vec3,
    v: Vec3,
    l: Vec3,
    base_color: Vec3,
    mat: &RenderMaterial,
) -> Vec3 {
    let n_dot_l = n.dot(l);
    let n_dot_v = n.dot(v).max(1e-4);
    let metallic = mat.metallic;
    let roughness = mat.roughness;
    let clearcoat = mat.clearcoat;
    let subsurface = mat.subsurface;
    let sheen = mat.sheen;

    let mut total = Vec3::ZERO;
    if n_dot_l > 0.0 {
        let h = (v + l).normalize_or_zero();
        let n_dot_h = n.dot(h).max(0.0);
        let v_dot_h = v.dot(h).max(0.0);

        let f0 = Vec3::splat(0.04).lerp(base_color, metallic);
        let f = fresnel_schlick(v_dot_h, f0);
        let d = d_ggx(n_dot_h, roughness);
        let g = g_smith(n_dot_v, n_dot_l, roughness);
        let spec = (d * g * f) / (4.0 * n_dot_v * n_dot_l).max(1e-4);

        let kd = (Vec3::ONE - f) * (1.0 - metallic);
        let diff = kd * (1.0 - subsurface * 0.65) * base_color / PI;
        total += (diff + spec) * n_dot_l;

        if clearcoat > 0.0 {
            let fc = fresnel_schlick(v_dot_h, Vec3::splat(0.04)).x;
            let dc = d_ggx(n_dot_h, 0.08);
            let gc = g_smith(n_dot_v, n_dot_l, 0.08);
            total += Vec3::splat(clearcoat * (dc * gc * fc) / (4.0 * n_dot_v * n_dot_l).max(1e-4))
                * n_dot_l;
        }
        if sheen > 0.0 {
            let grazing = (1.0 - n_dot_v).powi(3);
            total += Vec3::from_array(mat.sheen_tint) * (sheen * grazing / PI) * n_dot_l;
        }
    }

    if subsurface > 0.0 {
        let wrap = 0.5f32;
        let wrap_nl = ((n_dot_l + wrap) / (1.0 + wrap)).max(0.0);
        let s_col = mat
            .subsurface_color
            .map(Vec3::from_array)
            .unwrap_or(base_color);
        total += s_col * (subsurface * 0.65 * wrap_nl / PI);
    }

    total
}

pub(crate) fn build_shadow_catcher_flags(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
) -> Vec<bool> {
    let sc_map: HashMap<&str, bool> = scene
        .objects
        .iter()
        .map(|o| (o.id.as_str(), o.is_shadow_catcher))
        .collect();
    let mut flags = vec![false; objects.len()];
    for obj in objects {
        let base_id = obj.instance_group_id.as_deref().unwrap_or(obj.id.as_str());
        if let Some(&is_sc) = sc_map.get(obj.id.as_str()).or_else(|| sc_map.get(base_id)) {
            if obj.index < flags.len() {
                flags[obj.index] = is_sc;
            }
        }
    }
    flags
}

fn eval_direct_lights_mode(
    hit_pos: Vec3,
    n: Vec3,
    v: Vec3,
    base_color: Vec3,
    mat: &RenderMaterial,
    lights: &[LightSpec],
    bvh: &SceneBvh,
    rng: &mut Rng,
    cast_shadows: bool,
) -> Vec3 {
    let mut rad = Vec3::ZERO;
    let origin = hit_pos + n * 1e-4;

    for light in lights {
        match light {
            LightSpec::Directional {
                direction,
                color,
                intensity,
            } => {
                let l_dir = (-Vec3::from_array(*direction)).normalize_or_zero();
                let occluded = cast_shadows
                    && bvh.intersect_any(origin.to_array(), l_dir.to_array(), 1e-4, 1e5);
                if (n.dot(l_dir) > 0.0 || mat.subsurface > 0.0) && !occluded {
                    let li = Vec3::from_array(*color) * *intensity;
                    rad += eval_pbr_brdf(n, v, l_dir, base_color, mat) * li;
                }
            }
            LightSpec::Point {
                position,
                color,
                intensity,
            } => {
                let to_l = Vec3::from_array(*position) - hit_pos;
                let dist_sq = to_l.length_squared();
                if dist_sq > 1e-6 {
                    let dist = dist_sq.sqrt();
                    let l_dir = to_l / dist;
                    let occluded = cast_shadows
                        && bvh.intersect_any(origin.to_array(), l_dir.to_array(), 1e-4, dist - 1e-4);
                    if (n.dot(l_dir) > 0.0 || mat.subsurface > 0.0) && !occluded {
                        let li = Vec3::from_array(*color) * (*intensity / dist_sq);
                        rad += eval_pbr_brdf(n, v, l_dir, base_color, mat) * li;
                    }
                }
            }
            LightSpec::Spot {
                position,
                target,
                color,
                intensity,
                inner_cone_deg,
                outer_cone_deg,
            } => {
                let lp = Vec3::from_array(*position);
                let to_l = lp - hit_pos;
                let dist_sq = to_l.length_squared();
                if dist_sq > 1e-6 {
                    let dist = dist_sq.sqrt();
                    let l_dir = to_l / dist;
                    let spot_axis = (Vec3::from_array(*target) - lp).normalize_or_zero();
                    let cos_ang = (-l_dir).dot(spot_axis);
                    let cos_inner = inner_cone_deg.to_radians().cos();
                    let cos_outer = outer_cone_deg.to_radians().cos();
                    let falloff =
                        ((cos_ang - cos_outer) / (cos_inner - cos_outer).max(1e-5)).clamp(0.0, 1.0);
                    let occluded = cast_shadows
                        && bvh.intersect_any(origin.to_array(), l_dir.to_array(), 1e-4, dist - 1e-4);
                    if falloff > 0.0 && (n.dot(l_dir) > 0.0 || mat.subsurface > 0.0) && !occluded {
                        let li = Vec3::from_array(*color) * ((*intensity * falloff) / dist_sq);
                        rad += eval_pbr_brdf(n, v, l_dir, base_color, mat) * li;
                    }
                }
            }
            LightSpec::Area {
                position,
                target,
                width,
                height,
                color,
                intensity,
            } => {
                let center = Vec3::from_array(*position);
                let normal_l = (Vec3::from_array(*target) - center).normalize_or_zero();
                let up_hint = if normal_l.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
                let tangent = normal_l.cross(up_hint).normalize();
                let bitangent = tangent.cross(normal_l).normalize();
                let u_off = (rng.next_f32() - 0.5) * *width;
                let v_off = (rng.next_f32() - 0.5) * *height;
                let sample_pt = center + tangent * u_off + bitangent * v_off;
                let to_l = sample_pt - hit_pos;
                let dist_sq = to_l.length_squared();
                if dist_sq > 1e-6 {
                    let dist = dist_sq.sqrt();
                    let l_dir = to_l / dist;
                    let cos_l = (-l_dir).dot(normal_l);
                    let occluded = cast_shadows
                        && bvh.intersect_any(origin.to_array(), l_dir.to_array(), 1e-4, dist - 1e-4);
                    if cos_l > 0.0 && (n.dot(l_dir) > 0.0 || mat.subsurface > 0.0) && !occluded {
                        let area = (*width) * (*height);
                        let li = Vec3::from_array(*color) * (*intensity * area * cos_l / dist_sq);
                        rad += eval_pbr_brdf(n, v, l_dir, base_color, mat) * li;
                    }
                }
            }
        }
    }

    rad
}

fn eval_direct_lights(
    hit_pos: Vec3,
    n: Vec3,
    v: Vec3,
    base_color: Vec3,
    mat: &RenderMaterial,
    lights: &[LightSpec],
    bvh: &SceneBvh,
    rng: &mut Rng,
) -> Vec3 {
    eval_direct_lights_mode(hit_pos, n, v, base_color, mat, lights, bvh, rng, true)
}

#[inline]
fn bt709_lum(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

fn compute_shadow_alpha_at(
    hit_pos: Vec3,
    shading_n: Vec3,
    v: Vec3,
    albedo: Vec3,
    mat: &RenderMaterial,
    lights: &[LightSpec],
    bvh: &SceneBvh,
    rng: &mut Rng,
) -> f32 {
    if lights.is_empty() {
        return 0.0;
    }
    let mut rng_lit = *rng;
    let lit = eval_direct_lights_mode(hit_pos, shading_n, v, albedo, mat, lights, bvh, &mut rng_lit, true);
    let mut rng_unocc = *rng;
    let unocc =
        eval_direct_lights_mode(hit_pos, shading_n, v, albedo, mat, lights, bvh, &mut rng_unocc, false);
    *rng = rng_lit;
    let lu = bt709_lum(unocc);
    if lu > 1e-5 {
        (1.0 - bt709_lum(lit) / lu).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

struct PrimaryHitSample {
    albedo: [f32; 3],
    normal: [f32; 3],
    depth: f32,
    object_id: u32,
    shadow_alpha: f32,
}

fn trace_path(
    mut ray_origin: Vec3,
    mut ray_dir: Vec3,
    scene: &SceneDocument,
    bvh: &SceneBvh,
    materials: &[RenderMaterial],
    obj_mats: &[u32],
    shadow_catchers: &[bool],
    env_map: Option<&EnvMap>,
    max_bounces: u32,
    indirect_clamp: f32,
    fast_raster: bool,
    rng: &mut Rng,
) -> ([f32; 4], PrimaryHitSample) {
    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut primary_alpha = 1.0f32;
    let mut gbuf = PrimaryHitSample {
        albedo: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 0.0],
        depth: scene.camera.far,
        object_id: u32::MAX,
        shadow_alpha: 0.0,
    };

    let bounces = if fast_raster { 1 } else { max_bounces.max(1) };

    for bounce in 0..bounces {
        let t_min = if bounce == 0 { scene.camera.near } else { 1e-4 };
        let t_max = if bounce == 0 { scene.camera.far } else { 1e5 };

        let Some(hit) = bvh.intersect_closest(ray_origin.to_array(), ray_dir.to_array(), t_min, t_max) else {
            let (env_rgb, env_a) = eval_environment(&scene.environment, env_map, ray_dir);
            if bounce == 0 {
                primary_alpha = env_a;
                gbuf.albedo = env_rgb;
                gbuf.object_id = u32::MAX;
            }
            let contrib = throughput * Vec3::from_array(env_rgb);
            radiance += clamp_contrib(contrib, bounce, indirect_clamp);
            break;
        };

        let hit_pos = ray_origin + ray_dir * hit.t;
        let geom_n = Vec3::from_array(hit.geom_normal).normalize_or_zero();
        let mut shading_n = Vec3::from_array(hit.shading_normal).normalize_or_zero();
        let front_face = ray_dir.dot(geom_n) < 0.0;
        if !front_face {
            shading_n = -shading_n;
        }
        let geom_oriented = if front_face { geom_n } else { -geom_n };

        let mat_idx = obj_mats.get(hit.object_idx as usize).copied().unwrap_or(0) as usize;
        let mat = materials.get(mat_idx).unwrap_or(&materials[0]);
        let (mut albedo_arr, alpha) = mat.sample_albedo(hit.uv);
        if let Some(proc_spec) = &mat.procedural {
            let pc = eval_procedural_color(proc_spec, hit_pos);
            albedo_arr = [albedo_arr[0] * pc[0], albedo_arr[1] * pc[1], albedo_arr[2] * pc[2]];
        }
        let albedo = Vec3::from_array(albedo_arr);

        if bounce == 0 {
            primary_alpha = alpha;
            gbuf.albedo = albedo_arr;
            gbuf.normal = shading_n.to_array();
            gbuf.depth = hit.t;
            gbuf.object_id = hit.object_idx;
        }

        // Emissive contribution
        let emit = Vec3::from_array(mat.emissive);
        if emit.length_squared() > 0.0 {
            radiance += clamp_contrib(throughput * emit, bounce, indirect_clamp);
        }

        let v = -ray_dir;

        if bounce == 0
            && shadow_catchers
                .get(hit.object_idx as usize)
                .copied()
                .unwrap_or(false)
        {
            let sc_alpha = compute_shadow_alpha_at(
                hit_pos,
                shading_n,
                v,
                albedo,
                mat,
                &scene.lights,
                bvh,
                rng,
            );
            gbuf.shadow_alpha = sc_alpha;
            if matches!(scene.environment, EnvironmentSpec::Transparent) {
                return ([0.0, 0.0, 0.0, sc_alpha], gbuf);
            }
        }

        // Refractive dielectric path
        if mat.transmission > 0.01 && rng.next_f32() < mat.transmission {
            let eta = if front_face { 1.0 / mat.ior } else { mat.ior };
            let cos_theta = v.dot(shading_n).clamp(-1.0, 1.0);
            let f_dielec = fresnel_dielectric(cos_theta, eta);
            let sin2_t = eta * eta * (1.0 - cos_theta * cos_theta);

            // Microfacet roughness perturbation on glass normal
            let h = if mat.roughness > 0.05 {
                ggx_sample_half(shading_n, mat.roughness, rng.next_f32(), rng.next_f32())
            } else {
                shading_n
            };

            if sin2_t > 1.0 || rng.next_f32() < f_dielec {
                ray_dir = (ray_dir - 2.0 * ray_dir.dot(h) * h).normalize();
                ray_origin = hit_pos + geom_oriented * 1e-4;
            } else {
                let cos_i = (-ray_dir).dot(h).clamp(0.0, 1.0);
                let sin2_i = (1.0 - cos_i * cos_i).max(0.0);
                let cos_t = (1.0 - eta * eta * sin2_i).max(0.0).sqrt();
                ray_dir = (eta * ray_dir + (eta * cos_i - cos_t) * h).normalize();
                ray_origin = hit_pos - geom_oriented * 1e-4;
                throughput *= albedo;
            }
            continue;
        }

        // Next Event Estimation (direct lights)
        let direct = eval_direct_lights(
            hit_pos,
            shading_n,
            v,
            albedo,
            mat,
            &scene.lights,
            bvh,
            rng,
        );
        radiance += clamp_contrib(throughput * direct, bounce, indirect_clamp);

        if fast_raster {
            // Simple ambient IBL term for fast CPU raster mode
            let (sky_amb, _) = eval_environment(&scene.environment, env_map, shading_n);
            radiance += throughput * albedo * (1.0 - mat.metallic * 0.7) * Vec3::from_array(sky_amb) * 0.45;
            break;
        }

        // Indirect bounce importance sampling (specular vs diffuse)
        let spec_prob = (0.15 + 0.85 * mat.metallic).clamp(0.15, 0.95);
        let new_dir;
        let brdf_weight;
        if rng.next_f32() < spec_prob {
            let h = ggx_sample_half(shading_n, mat.roughness, rng.next_f32(), rng.next_f32());
            new_dir = (ray_dir - 2.0 * ray_dir.dot(h) * h).normalize();
            let n_dot_l = shading_n.dot(new_dir);
            let n_dot_v = shading_n.dot(v).max(1e-4);
            let n_dot_h = shading_n.dot(h).max(1e-4);
            let v_dot_h = v.dot(h).max(1e-4);
            if n_dot_l <= 0.0 {
                break;
            }
            let f0 = Vec3::splat(0.04).lerp(albedo, mat.metallic);
            let f = fresnel_schlick(v_dot_h, f0);
            let g = g_smith(n_dot_v, n_dot_l, mat.roughness);
            brdf_weight = (f * g * v_dot_h) / ((n_dot_v * n_dot_h * spec_prob).max(1e-4));
        } else {
            new_dir = cosine_hemisphere(shading_n, rng.next_f32(), rng.next_f32());
            let kd = (1.0 - mat.metallic).max(0.0) / (1.0 - spec_prob).max(1e-4);
            brdf_weight = albedo * kd;
        }

        throughput *= brdf_weight;
        ray_origin = hit_pos + geom_oriented * 1e-4;
        ray_dir = new_dir;

        // Russian Roulette after bounce 3
        if bounce >= 3 {
            let p = throughput.max_element().clamp(0.05, 0.95);
            if rng.next_f32() > p {
                break;
            }
            throughput /= p;
        }
    }

    let c = sanitize_rgb(radiance.to_array());
    ([c[0], c[1], c[2], primary_alpha], gbuf)
}

#[inline]
fn clamp_contrib(contrib: Vec3, bounce: u32, indirect_clamp: f32) -> Vec3 {
    let safe = Vec3::from_array(sanitize_rgb(contrib.to_array()));
    if bounce == 0 || indirect_clamp <= 0.0 {
        return safe;
    }
    let m = safe.max_element();
    if m > indirect_clamp {
        safe * (indirect_clamp / m)
    } else {
        safe
    }
}

pub(crate) fn resolve_camera_optics(camera: &CameraSpec, objects: &[ResolvedObject]) -> (f32, f32, f32) {
    let fov_y_deg = camera.effective_fov_y_deg();
    let cam_pos = Vec3::from_array(camera.position);
    let cam_target = Vec3::from_array(camera.target);

    let focus_dist = if let Some(fd) = camera.focus_distance_m {
        fd.max(0.05)
    } else if let Some(tid) = &camera.focus_target_id {
        objects
            .iter()
            .find(|o| o.id == *tid)
            .map(|o| (Vec3::from_array(o.world_aabb.center()) - cam_pos).length().max(0.05))
            .unwrap_or_else(|| (cam_target - cam_pos).length().max(0.05))
    } else {
        (cam_target - cam_pos).length().max(0.05)
    };

    let lens_radius = match camera.f_stop {
        Some(n) if n.is_finite() && n >= 0.5 => {
            let h_mm = if camera.sensor_height_mm.is_finite() && camera.sensor_height_mm > 0.0 {
                camera.sensor_height_mm
            } else {
                24.0
            };
            let focal_mm = camera.focal_length_mm.unwrap_or_else(|| {
                let tan_half = (fov_y_deg.to_radians() * 0.5).tan().max(1e-4);
                h_mm / (2.0 * tan_half)
            });
            (focal_mm.max(1.0) * 0.001) / (2.0 * n)
        }
        _ => 0.0,
    };

    (fov_y_deg, focus_dist, lens_radius)
}

#[inline]
fn sample_concentric_disk(u1: f32, u2: f32) -> (f32, f32) {
    let sx = 2.0 * u1 - 1.0;
    let sy = 2.0 * u2 - 1.0;
    if sx.abs() < 1e-6 && sy.abs() < 1e-6 {
        return (0.0, 0.0);
    }
    let (r, theta) = if sx.abs() > sy.abs() {
        (sx, (std::f32::consts::FRAC_PI_4) * (sy / sx))
    } else {
        (
            sy,
            std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (sx / sy),
        )
    };
    (r * theta.cos(), r * theta.sin())
}

pub fn render_cpu(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    engine: RenderEngine,
    samples: u32,
    max_bounces: u32,
    seed: u64,
    indirect_clamp: f32,
    with_gbuffer: bool,
    cache: Option<&mut SessionAssetCache>,
) -> Result<HdrFrameBuffer, RenderError> {
    let width = scene.width;
    let height = scene.height;
    let (materials, obj_mats, mat_map) = build_material_table(scene, objects)?;
    let bvh = prismx_geom::build_world_bvh(objects, &mat_map);
    let env_map = resolve_scene_env(scene, cache)?;
    let shadow_catchers = build_shadow_catcher_flags(scene, objects);
    let has_shadow_catcher = shadow_catchers.iter().any(|&v| v);

    let cam_pos = Vec3::from_array(scene.camera.position);
    let cam_target = Vec3::from_array(scene.camera.target);
    let cam_up_hint = Vec3::from_array(scene.camera.up).normalize_or_zero();
    let forward = (cam_target - cam_pos).normalize_or_zero();
    let right = forward.cross(cam_up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = width as f32 / height.max(1) as f32;
    let (fov_y_deg, focus_dist, lens_radius) = resolve_camera_optics(&scene.camera, objects);
    let tan_half_fov = (fov_y_deg.to_radians() * 0.5).tan();

    let fast_raster = matches!(engine, RenderEngine::Raster);
    let spp = if fast_raster { 1 } else { samples.max(1) };

    const TILE: u32 = 16;
    let tiles_x = width.div_ceil(TILE);
    let tiles_y = height.div_ceil(TILE);
    let tile_coords: Vec<(u32, u32)> = (0..tiles_y)
        .flat_map(|ty| (0..tiles_x).map(move |tx| (tx, ty)))
        .collect();

    struct TileOut {
        tx: u32,
        ty: u32,
        rgba: Vec<[f32; 4]>,
        gbuf: Vec<PrimaryHitSample>,
        sc: Vec<f32>,
    }

    let tile_outputs: Vec<TileOut> = tile_coords
        .into_par_iter()
        .map(|(tx, ty)| {
            let x0 = tx * TILE;
            let y0 = ty * TILE;
            let x1 = (x0 + TILE).min(width);
            let y1 = (y0 + TILE).min(height);
            let tw = x1 - x0;
            let th = y1 - y0;
            let mut tile_px = Vec::with_capacity((tw * th) as usize);
            let mut tile_gbuf = if with_gbuffer {
                Vec::with_capacity((tw * th) as usize)
            } else {
                Vec::new()
            };
            let mut tile_sc = if has_shadow_catcher {
                Vec::with_capacity((tw * th) as usize)
            } else {
                Vec::new()
            };

            for y in y0..y1 {
                for x in x0..x1 {
                    let mut sum = [0.0f32; 4];
                    let mut sum_sc = 0.0f32;
                    let mut first_gbuf = None;
                    for s in 0..spp {
                        let mut rng = Rng::from_pixel(seed, x, y, s);
                        let (jx, jy) = if spp > 1 {
                            (rng.next_f32(), rng.next_f32())
                        } else {
                            (0.5, 0.5)
                        };
                        let u = ((x as f32 + jx) / width as f32) * 2.0 - 1.0;
                        let v = 1.0 - ((y as f32 + jy) / height as f32) * 2.0;
                        let pinhole_dir = (forward
                            + right * (u * tan_half_fov * aspect)
                            + up * (v * tan_half_fov))
                            .normalize();
                        let (ray_ro, ray_rd) = if lens_radius > 0.0 && !fast_raster {
                            let (dx, dy) = sample_concentric_disk(rng.next_f32(), rng.next_f32());
                            let plane_t = focus_dist / pinhole_dir.dot(forward).max(1e-4);
                            let p_focus = cam_pos + pinhole_dir * plane_t;
                            let ro_dof = cam_pos + right * (dx * lens_radius) + up * (dy * lens_radius);
                            (ro_dof, (p_focus - ro_dof).normalize())
                        } else {
                            (cam_pos, pinhole_dir)
                        };
                        let (sample_col, ghit) = trace_path(
                            ray_ro,
                            ray_rd,
                            scene,
                            &bvh,
                            &materials,
                            &obj_mats,
                            &shadow_catchers,
                            env_map.as_deref(),
                            max_bounces,
                            indirect_clamp,
                            fast_raster,
                            &mut rng,
                        );
                        sum_sc += ghit.shadow_alpha;
                        if first_gbuf.is_none() {
                            first_gbuf = Some(ghit);
                        }
                        sum[0] += sample_col[0];
                        sum[1] += sample_col[1];
                        sum[2] += sample_col[2];
                        sum[3] += sample_col[3];
                    }
                    let inv = 1.0 / spp as f32;
                    tile_px.push([sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]);
                    if has_shadow_catcher {
                        tile_sc.push(sum_sc * inv);
                    }
                    if with_gbuffer {
                        tile_gbuf.push(first_gbuf.unwrap());
                    }
                }
            }
            TileOut {
                tx,
                ty,
                rgba: tile_px,
                gbuf: tile_gbuf,
                sc: tile_sc,
            }
        })
        .collect();

    let total_px = (width * height) as usize;
    let mut rgba = vec![[0.0f32; 4]; total_px];
    let mut g_albedo = if with_gbuffer { Some(vec![[0.0f32; 3]; total_px]) } else { None };
    let mut g_normal = if with_gbuffer { Some(vec![[0.0f32; 3]; total_px]) } else { None };
    let mut g_depth = if with_gbuffer { Some(vec![0.0f32; total_px]) } else { None };
    let mut g_obj = if with_gbuffer { Some(vec![u32::MAX; total_px]) } else { None };
    let mut g_sc = if has_shadow_catcher {
        Some(vec![0.0f32; total_px])
    } else {
        None
    };

    for t in tile_outputs {
        let x0 = t.tx * TILE;
        let y0 = t.ty * TILE;
        let tw = ((t.tx + 1) * TILE).min(width) - x0;
        let th = ((t.ty + 1) * TILE).min(height) - y0;
        for dy in 0..th {
            let src_start = (dy * tw) as usize;
            let dst_start = ((y0 + dy) * width + x0) as usize;
            rgba[dst_start..dst_start + tw as usize]
                .copy_from_slice(&t.rgba[src_start..src_start + tw as usize]);
            if has_shadow_catcher {
                let sc_buf = g_sc.as_mut().unwrap();
                sc_buf[dst_start..dst_start + tw as usize]
                    .copy_from_slice(&t.sc[src_start..src_start + tw as usize]);
            }
            if with_gbuffer {
                let alb = g_albedo.as_mut().unwrap();
                let nrm = g_normal.as_mut().unwrap();
                let dep = g_depth.as_mut().unwrap();
                let oid = g_obj.as_mut().unwrap();
                for dx in 0..tw as usize {
                    let g = &t.gbuf[src_start + dx];
                    alb[dst_start + dx] = g.albedo;
                    nrm[dst_start + dx] = g.normal;
                    dep[dst_start + dx] = g.depth;
                    oid[dst_start + dx] = g.object_id;
                }
            }
        }
    }

    let _ = Mat3::IDENTITY;

    Ok(HdrFrameBuffer {
        width,
        height,
        rgba,
        albedo: g_albedo,
        normal: g_normal,
        depth: g_depth,
        object_ids: g_obj,
        shadow_catcher: g_sc,
    })
}

pub(crate) fn populate_primary_aovs_and_shadow_catcher(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    hdr: &mut HdrFrameBuffer,
    need_gbuffer: bool,
    need_shadow_catcher: bool,
) -> Result<(), RenderError> {
    let have_gbuf = hdr.albedo.is_some()
        && hdr.normal.is_some()
        && hdr.depth.is_some()
        && hdr.object_ids.is_some();
    let have_sc = !need_shadow_catcher || hdr.shadow_catcher.is_some();
    if (!need_gbuffer || have_gbuf) && have_sc {
        return Ok(());
    }

    let w = hdr.width;
    let h = hdr.height;
    let total_px = (w as usize) * (h as usize);
    let (materials, obj_mats, mat_map) = build_material_table(scene, objects)?;
    let bvh = prismx_geom::build_world_bvh(objects, &mat_map);
    let shadow_catchers = build_shadow_catcher_flags(scene, objects);
    let transparent_env = matches!(scene.environment, EnvironmentSpec::Transparent);
    let composite_sc = need_shadow_catcher && hdr.shadow_catcher.is_none();
    let area_light_present = scene
        .lights
        .iter()
        .any(|l| matches!(l, LightSpec::Area { .. }));
    let sc_samples = if area_light_present { 4u32 } else { 1u32 };

    let cam_pos = Vec3::from_array(scene.camera.position);
    let cam_target = Vec3::from_array(scene.camera.target);
    let cam_up_hint = Vec3::from_array(scene.camera.up).normalize_or_zero();
    let forward = (cam_target - cam_pos).normalize_or_zero();
    let right = forward.cross(cam_up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = w as f32 / h.max(1) as f32;
    let (fov_y_deg, _, _) = resolve_camera_optics(&scene.camera, objects);
    let tan_half_fov = (fov_y_deg.to_radians() * 0.5).tan();

    let rows: Vec<Vec<(PrimaryHitSample, bool)>> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(w as usize);
            let v_ndc = 1.0 - ((y as f32 + 0.5) / h as f32) * 2.0;
            for x in 0..w {
                let u_ndc = ((x as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let ray_dir = (forward
                    + right * (u_ndc * tan_half_fov * aspect)
                    + up * (v_ndc * tan_half_fov))
                    .normalize();
                let Some(hit) = bvh.intersect_closest(
                    cam_pos.to_array(),
                    ray_dir.to_array(),
                    scene.camera.near,
                    scene.camera.far,
                ) else {
                    row.push((
                        PrimaryHitSample {
                            albedo: [0.0, 0.0, 0.0],
                            normal: [0.0, 0.0, 0.0],
                            depth: scene.camera.far,
                            object_id: u32::MAX,
                            shadow_alpha: 0.0,
                        },
                        false,
                    ));
                    continue;
                };

                let hit_pos = cam_pos + ray_dir * hit.t;
                let geom_n = Vec3::from_array(hit.geom_normal).normalize_or_zero();
                let mut shading_n = Vec3::from_array(hit.shading_normal).normalize_or_zero();
                if ray_dir.dot(geom_n) >= 0.0 {
                    shading_n = -shading_n;
                }
                let mat_idx = obj_mats.get(hit.object_idx as usize).copied().unwrap_or(0) as usize;
                let mat = materials.get(mat_idx).unwrap_or(&materials[0]);
                let (mut albedo_arr, _) = mat.sample_albedo(hit.uv);
                if let Some(proc_spec) = &mat.procedural {
                    let pc = eval_procedural_color(proc_spec, hit_pos);
                    albedo_arr = [albedo_arr[0] * pc[0], albedo_arr[1] * pc[1], albedo_arr[2] * pc[2]];
                }
                let is_sc = shadow_catchers
                    .get(hit.object_idx as usize)
                    .copied()
                    .unwrap_or(false);
                let sc_alpha = if composite_sc && is_sc {
                    let v = -ray_dir;
                    let albedo_vec = Vec3::from_array(albedo_arr);
                    let mut sum_sa = 0.0f32;
                    for s in 0..sc_samples {
                        let mut rng = Rng::from_pixel(17, x, y, s);
                        sum_sa += compute_shadow_alpha_at(
                            hit_pos,
                            shading_n,
                            v,
                            albedo_vec,
                            mat,
                            &scene.lights,
                            &bvh,
                            &mut rng,
                        );
                    }
                    sum_sa / sc_samples as f32
                } else {
                    0.0
                };
                row.push((
                    PrimaryHitSample {
                        albedo: albedo_arr,
                        normal: shading_n.to_array(),
                        depth: hit.t,
                        object_id: hit.object_idx,
                        shadow_alpha: sc_alpha,
                    },
                    is_sc,
                ));
            }
            row
        })
        .collect();

    if need_gbuffer && !have_gbuf {
        let mut g_alb = vec![[0.0f32; 3]; total_px];
        let mut g_nrm = vec![[0.0f32; 3]; total_px];
        let mut g_dep = vec![scene.camera.far; total_px];
        let mut g_oid = vec![u32::MAX; total_px];
        for (y, row) in rows.iter().enumerate() {
            for (x, (sample, _)) in row.iter().enumerate() {
                let idx = y * (w as usize) + x;
                g_alb[idx] = sample.albedo;
                g_nrm[idx] = sample.normal;
                g_dep[idx] = sample.depth;
                g_oid[idx] = sample.object_id;
            }
        }
        hdr.albedo = Some(g_alb);
        hdr.normal = Some(g_nrm);
        hdr.depth = Some(g_dep);
        hdr.object_ids = Some(g_oid);
    }

    if composite_sc {
        let mut sc_buf = vec![0.0f32; total_px];
        for (y, row) in rows.iter().enumerate() {
            for (x, (sample, is_sc)) in row.iter().enumerate() {
                let idx = y * (w as usize) + x;
                if *is_sc {
                    sc_buf[idx] = sample.shadow_alpha;
                    if transparent_env {
                        hdr.rgba[idx] = [0.0, 0.0, 0.0, sample.shadow_alpha];
                    }
                }
            }
        }
        hdr.shadow_catcher = Some(sc_buf);
    }

    Ok(())
}
