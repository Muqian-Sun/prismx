use crate::cpu_pathtrace::HdrFrameBuffer;
use rayon::prelude::*;

const B3_KERNEL: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

#[inline]
fn luminance(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Faithful Dammertz et al. (HPG 2010) Edge-Avoiding A-Trous Wavelet Denoiser.
/// Guided by albedo, shading normal, linear depth, and object_id boundaries.
pub fn denoise_a_trous(hdr: &mut HdrFrameBuffer, iterations: u32) {
    let iters = iterations.clamp(1, 8);
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    if w == 0 || h == 0 || hdr.rgba.len() != w * h {
        return;
    }

    let Some(albedo) = hdr.albedo.as_ref() else {
        return;
    };
    let Some(normal) = hdr.normal.as_ref() else {
        return;
    };
    let Some(depth) = hdr.depth.as_ref() else {
        return;
    };
    let Some(obj_ids) = hdr.object_ids.as_ref() else {
        return;
    };
    if albedo.len() != w * h || normal.len() != w * h || depth.len() != w * h || obj_ids.len() != w * h
    {
        return;
    }

    let mut ping = hdr.rgba.clone();
    let mut pong = vec![[0.0f32; 4]; w * h];

    for iter in 0..iters {
        let step = 1isize << iter;
        // Relax color weight across larger steps while keeping structural edge-stopping tight
        let sigma_c_sq = (0.75f32 / (1.0 + 0.4 * iter as f32)).powi(2).max(1e-4);

        let src: &[[f32; 4]] = &ping;
        pong.par_chunks_mut(w).enumerate().for_each(|(py, row_out)| {
            let py_i = py as isize;
            for px in 0..w {
                let p_idx = py * w + px;
                let center_px = src[p_idx];
                let center_id = obj_ids[p_idx];
                if center_id == u32::MAX {
                    row_out[px] = center_px;
                    continue;
                }

                let c_rgb = [center_px[0], center_px[1], center_px[2]];
                let c_lum = luminance(c_rgb);
                let c_alb = albedo[p_idx];
                let c_nrm = normal[p_idx];
                let c_dep = depth[p_idx];
                let depth_scale = (0.15 * c_dep).max(1e-3);

                let px_i = px as isize;
                let mut sum_rgb = [0.0f32; 3];
                let mut sum_w = 0.0f32;

                for ky in -2isize..=2 {
                    let qy = (py_i + ky * step).clamp(0, h as isize - 1) as usize;
                    let kwy = B3_KERNEL[(ky + 2) as usize];
                    for kx in -2isize..=2 {
                        let qx = (px_i + kx * step).clamp(0, w as isize - 1) as usize;
                        let q_idx = qy * w + qx;

                        if obj_ids[q_idx] != center_id {
                            continue;
                        }

                        let q_px = src[q_idx];
                        let q_rgb = [q_px[0], q_px[1], q_px[2]];
                        if !q_rgb[0].is_finite() || !q_rgb[1].is_finite() || !q_rgb[2].is_finite() {
                            continue;
                        }

                        // Normal edge-stopping weight
                        let q_nrm = normal[q_idx];
                        let n_dot = (c_nrm[0] * q_nrm[0] + c_nrm[1] * q_nrm[1] + c_nrm[2] * q_nrm[2])
                            .clamp(0.0, 1.0);
                        let w_n = n_dot.powi(16);

                        // Albedo edge-stopping weight
                        let q_alb = albedo[q_idx];
                        let da2 = (c_alb[0] - q_alb[0]).powi(2)
                            + (c_alb[1] - q_alb[1]).powi(2)
                            + (c_alb[2] - q_alb[2]).powi(2);
                        let w_a = (-da2 / 0.12).exp();

                        // Depth edge-stopping weight
                        let dd = (c_dep - depth[q_idx]).abs() / depth_scale;
                        let w_z = (-dd).exp();

                        // Radiance / luminance similarity weight (scaled relative to brightness so HDR edges hold)
                        let q_lum = luminance(q_rgb);
                        let lum_norm = (c_lum + q_lum).max(0.25);
                        let dc = ((c_lum - q_lum) / lum_norm).powi(2);
                        let w_c = (-dc / sigma_c_sq).exp();

                        let w_total = kwy * B3_KERNEL[(kx + 2) as usize] * w_n * w_a * w_z * w_c;
                        sum_rgb[0] += q_rgb[0] * w_total;
                        sum_rgb[1] += q_rgb[1] * w_total;
                        sum_rgb[2] += q_rgb[2] * w_total;
                        sum_w += w_total;
                    }
                }

                if sum_w > 1e-6 {
                    row_out[px] = [
                        sum_rgb[0] / sum_w,
                        sum_rgb[1] / sum_w,
                        sum_rgb[2] / sum_w,
                        center_px[3],
                    ];
                } else {
                    row_out[px] = center_px;
                }
            }
        });

        std::mem::swap(&mut ping, &mut pong);
    }

    hdr.rgba = ping;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn std_dev(vals: &[f32]) -> f32 {
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
        var.sqrt()
    }

    #[test]
    fn denoise_smooths_flat_floor_noise_and_preserves_object_edge() {
        let w = 64u32;
        let h = 64u32;
        let n = (w * h) as usize;
        let mut rgba = vec![[0.0f32; 4]; n];
        let mut albedo = vec![[0.5f32; 3]; n];
        let normal = vec![[0.0f32, 1.0, 0.0]; n];
        let depth = vec![2.0f32; n];
        let mut object_ids = vec![0u32; n];

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let noise: f32 = if (x ^ y) & 1 == 0 { 0.15 } else { -0.15 };
                if x < 32 {
                    object_ids[idx] = 0;
                    albedo[idx] = [0.4, 0.4, 0.4];
                    rgba[idx] = [(0.5 + noise).max(0.0), (0.5 + noise).max(0.0), (0.5 + noise).max(0.0), 1.0];
                } else {
                    object_ids[idx] = 1;
                    albedo[idx] = [0.9, 0.2, 0.2];
                    rgba[idx] = [(2.0 + noise).max(0.0), 0.3, 0.2, 1.0];
                }
            }
        }

        let mut raw_left = Vec::new();
        for y in 8..56 {
            for x in 4..24 {
                let p = rgba[(y * w + x) as usize];
                raw_left.push(luminance([p[0], p[1], p[2]]));
            }
        }
        let raw_std = std_dev(&raw_left);

        let mut hdr = HdrFrameBuffer {
            width: w,
            height: h,
            rgba,
            albedo: Some(albedo),
            normal: Some(normal),
            depth: Some(depth),
            object_ids: Some(object_ids),
            shadow_catcher: None,
        };
        denoise_a_trous(&mut hdr, 3);

        let mut den_left = Vec::new();
        for y in 8..56 {
            for x in 4..24 {
                let p = hdr.rgba[(y * w + x) as usize];
                den_left.push(luminance([p[0], p[1], p[2]]));
            }
        }
        let den_std = std_dev(&den_left);
        assert!(den_std < raw_std * 0.25, "expected noise reduction: raw={raw_std}, den={den_std}");

        // Object boundary pixel (x=31 vs x=32) must stay sharp with zero bleeding from bright object 1
        let left_edge = hdr.rgba[(32 * w + 31) as usize][0];
        let right_edge = hdr.rgba[(32 * w + 32) as usize][0];
        assert!(left_edge < 0.7 && right_edge > 1.7, "edge bled: left={left_edge}, right={right_edge}");
    }
}
