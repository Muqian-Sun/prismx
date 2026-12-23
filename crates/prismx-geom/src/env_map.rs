use crate::cache::SessionAssetCache;
use crate::GeomError;
use glam::Vec3;
use std::f32::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct EnvMap {
    pub width: u32,
    pub height: u32,
    /// Linear RGB pixels stored row-major top-to-bottom.
    pub pixels: Vec<[f32; 3]>,
}

impl EnvMap {
    pub fn sample_dir(&self, dir: [f32; 3], rotation_rad: f32) -> [f32; 3] {
        let d = Vec3::from_array(dir).normalize_or_zero();
        if !d.is_finite() || self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let phi = d.z.atan2(d.x) + rotation_rad;
        let u = (phi.rem_euclid(TAU)) / TAU;
        let v = d.y.clamp(-1.0, 1.0).acos() / PI;

        let fx = u * (self.width as f32 - 1.0);
        let fy = v * (self.height as f32 - 1.0);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1) % self.width;
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let p00 = self.pixels[(y0 * self.width + x0) as usize];
        let p10 = self.pixels[(y0 * self.width + x1) as usize];
        let p01 = self.pixels[(y1 * self.width + x0) as usize];
        let p11 = self.pixels[(y1 * self.width + x1) as usize];

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let a = p00[c] * (1.0 - tx) + p10[c] * tx;
            let b = p01[c] * (1.0 - tx) + p11[c] * tx;
            out[c] = (a * (1.0 - ty) + b * ty).max(0.0);
        }
        out
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn load_env_map(
    path: &str,
    cache: Option<&mut SessionAssetCache>,
) -> Result<Arc<EnvMap>, GeomError> {
    if let Some(c) = cache.as_ref() {
        if let Some(hit) = c.get_env(path) {
            return Ok(hit);
        }
    }

    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let env = if ext == "exr" {
        load_exr_env(p)?
    } else {
        let dyn_img = image::open(p)?;
        if ext == "hdr" {
            let rgb32 = dyn_img.to_rgb32f();
            let (width, height) = rgb32.dimensions();
            let pixels = rgb32
                .pixels()
                .map(|px| [px.0[0].max(0.0), px.0[1].max(0.0), px.0[2].max(0.0)])
                .collect();
            EnvMap {
                width,
                height,
                pixels,
            }
        } else {
            let rgb8 = dyn_img.to_rgb8();
            let (width, height) = rgb8.dimensions();
            let pixels = rgb8
                .pixels()
                .map(|px| {
                    [
                        srgb_to_linear(px.0[0] as f32 / 255.0),
                        srgb_to_linear(px.0[1] as f32 / 255.0),
                        srgb_to_linear(px.0[2] as f32 / 255.0),
                    ]
                })
                .collect();
            EnvMap {
                width,
                height,
                pixels,
            }
        }
    };

    let arc = Arc::new(env);
    if let Some(c) = cache {
        c.insert_env(path, Arc::clone(&arc));
    }
    Ok(arc)
}

fn load_exr_env(path: &Path) -> Result<EnvMap, GeomError> {
    struct Grid {
        width: usize,
        pixels: Vec<[f32; 3]>,
    }
    let layer = exr::prelude::read_first_rgba_layer_from_file(
        path,
        |res, _| Grid {
            width: res.x(),
            pixels: vec![[0.0; 3]; res.x() * res.y()],
        },
        |grid, pos, (r, g, b, _a): (f32, f32, f32, f32)| {
            let idx = pos.y() * grid.width + pos.x();
            if let Some(slot) = grid.pixels.get_mut(idx) {
                *slot = [
                    if r.is_finite() { r.max(0.0) } else { 0.0 },
                    if g.is_finite() { g.max(0.0) } else { 0.0 },
                    if b.is_finite() { b.max(0.0) } else { 0.0 },
                ];
            }
        },
    )?;
    let size = layer.layer_data.size;
    Ok(EnvMap {
        width: size.x() as u32,
        height: size.y() as u32,
        pixels: layer.layer_data.channel_data.pixels.pixels,
    })
}
