use crate::cpu_pathtrace::HdrFrameBuffer;
use crate::tonemap::{hdr_to_rgba16, hdr_to_rgba8};
use prismx_geom::ResolvedObject;
use prismx_ir::{AovPass, ToneMapper};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ObjectIdLegendEntry {
    pub index: u32,
    pub id: String,
    pub color_rgb8: [u8; 3],
    pub color_hex: String,
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = (h.fract() + 1.0).fract() * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Deterministic high-contrast color palette keyed by 1-based object index (matching EXR ObjectID).
pub fn deterministic_object_color(index_1based: u32) -> [u8; 3] {
    if index_1based == 0 {
        return [0, 0, 0];
    }
    // Mix with golden-ratio conjugate + SplitMix32 hash perturbation so adjacent objects diverge visually.
    let mut x = index_1based.wrapping_mul(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    let hue = ((index_1based.wrapping_sub(1) as f32) * 0.618_034 + (x & 0xFF) as f32 * 0.0005).fract();
    let val = if ((index_1based - 1) % 3) == 2 { 0.78 } else { 0.94 };
    let sat = if ((index_1based - 1) % 2) == 0 { 0.85 } else { 0.68 };
    let rgb = hsv_to_rgb(hue, sat, val);
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

pub fn build_object_id_legend(objects: &[ResolvedObject]) -> Vec<ObjectIdLegendEntry> {
    objects
        .iter()
        .map(|obj| {
            let idx1 = (obj.index as u32) + 1;
            let c = deterministic_object_color(idx1);
            ObjectIdLegendEntry {
                index: idx1,
                id: obj.id.clone(),
                color_rgb8: c,
                color_hex: format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2]),
            }
        })
        .collect()
}

pub fn extract_aov_hdr(
    hdr: &HdrFrameBuffer,
    pass: AovPass,
    objects: &[ResolvedObject],
    near_m: f32,
    depth_max_m: f32,
    for_exr: bool,
) -> Vec<[f32; 4]> {
    let total = (hdr.width as usize) * (hdr.height as usize);
    let _ = objects;
    match pass {
        AovPass::Beauty => hdr.rgba.clone(),
        AovPass::Alpha => hdr
            .rgba
            .iter()
            .map(|px| {
                let a = if px[3].is_finite() {
                    px[3].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if for_exr {
                    [a, a, a, a]
                } else {
                    [a, a, a, 1.0]
                }
            })
            .collect(),
        AovPass::ShadowCatcher => {
            if let Some(sc) = &hdr.shadow_catcher {
                sc.iter()
                    .map(|&v| {
                        let a = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
                        [0.0, 0.0, 0.0, a]
                    })
                    .collect()
            } else {
                vec![[0.0, 0.0, 0.0, 0.0]; total]
            }
        }
        AovPass::Depth => {
            let depth = hdr.depth.as_deref();
            let obj_ids = hdr.object_ids.as_deref();
            let span = (depth_max_m - near_m).max(1e-4);
            (0..total)
                .map(|i| {
                    let oid = obj_ids.and_then(|s| s.get(i).copied()).unwrap_or(u32::MAX);
                    let d = depth.and_then(|s| s.get(i).copied()).unwrap_or(0.0);
                    if oid == u32::MAX || !d.is_finite() || d <= 0.0 {
                        [0.0, 0.0, 0.0, 0.0]
                    } else if for_exr {
                        [d, d, d, 1.0]
                    } else {
                        let norm = (1.0 - (d - near_m) / span).clamp(0.0, 1.0);
                        [norm, norm, norm, 1.0]
                    }
                })
                .collect()
        }
        AovPass::Normal => {
            let normal = hdr.normal.as_deref();
            let obj_ids = hdr.object_ids.as_deref();
            (0..total)
                .map(|i| {
                    let oid = obj_ids.and_then(|s| s.get(i).copied()).unwrap_or(u32::MAX);
                    let n = normal.and_then(|s| s.get(i).copied()).unwrap_or([0.0; 3]);
                    if oid == u32::MAX || !n.iter().all(|v| v.is_finite()) {
                        [0.0, 0.0, 0.0, 0.0]
                    } else if for_exr {
                        [n[0], n[1], n[2], 1.0]
                    } else {
                        [
                            (n[0] * 0.5 + 0.5).clamp(0.0, 1.0),
                            (n[1] * 0.5 + 0.5).clamp(0.0, 1.0),
                            (n[2] * 0.5 + 0.5).clamp(0.0, 1.0),
                            1.0,
                        ]
                    }
                })
                .collect()
        }
        AovPass::ObjectId => {
            let obj_ids = hdr.object_ids.as_deref();
            (0..total)
                .map(|i| {
                    let oid = obj_ids.and_then(|s| s.get(i).copied()).unwrap_or(u32::MAX);
                    if oid == u32::MAX {
                        [0.0, 0.0, 0.0, 0.0]
                    } else {
                        let idx1 = oid.saturating_add(1);
                        let c = deterministic_object_color(idx1);
                        let r = c[0] as f32 / 255.0;
                        let g = c[1] as f32 / 255.0;
                        let b = c[2] as f32 / 255.0;
                        if for_exr {
                            [idx1 as f32, r, g, 1.0]
                        } else {
                            [r, g, b, 1.0]
                        }
                    }
                })
                .collect()
        }
    }
}

pub fn encode_aov_rgba8(pass: AovPass, data: &[[f32; 4]], mapper: ToneMapper) -> Vec<u8> {
    if matches!(pass, AovPass::Beauty) {
        return hdr_to_rgba8(data, mapper);
    }
    let mut out = Vec::with_capacity(data.len() * 4);
    for px in data {
        for &c in px {
            let v = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
            out.push((v * 255.0).round() as u8);
        }
    }
    out
}

pub fn encode_aov_rgba16(pass: AovPass, data: &[[f32; 4]], mapper: ToneMapper) -> Vec<u16> {
    if matches!(pass, AovPass::Beauty) {
        return hdr_to_rgba16(data, mapper);
    }
    let mut out = Vec::with_capacity(data.len() * 4);
    for px in data {
        for &c in px {
            let v = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
            out.push((v * 65535.0).round() as u16);
        }
    }
    out
}
