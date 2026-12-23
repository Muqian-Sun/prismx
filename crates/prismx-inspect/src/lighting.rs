use glam::{Mat3, Vec3};
use palette::{color_difference::Ciede2000, IntoColor, Lab, LinSrgb};
use prismx_geom::ResolvedObject;
use prismx_ir::SceneDocument;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectLightingSummary {
    pub id: String,
    pub is_static_support: bool,
    pub pixel_count: u32,
    pub frame_coverage_pct: f32,
    pub mean_luminance: f32,
    pub mean_ev: f32,
    pub p10_luminance: f32,
    pub p90_luminance: f32,
    pub key_fill_ratio: f32,
    pub crushed_shadow_pct: f32,
    pub clipped_highlight_pct: f32,
    pub contrast_delta_e: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightingWarning {
    pub code: String,
    pub severity: String,
    pub object_id: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightingReport {
    pub timing_ms: f64,
    pub resolution: [u32; 2],
    pub samples: u32,
    pub backend_used: String,
    pub mean_luminance: f32,
    pub median_luminance: f32,
    pub mean_ev: f32,
    pub p05_ev: f32,
    pub p95_ev: f32,
    pub dynamic_range_stops: f32,
    pub crushed_shadow_pct: f32,
    pub clipped_highlight_pct: f32,
    pub objects: Vec<ObjectLightingSummary>,
    pub warnings: Vec<LightingWarning>,
}

#[inline]
fn sanitize_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        if c[0].is_finite() { c[0].max(0.0) } else { 0.0 },
        if c[1].is_finite() { c[1].max(0.0) } else { 0.0 },
        if c[2].is_finite() { c[2].max(0.0) } else { 0.0 },
    ]
}

/// ITU-R BT.709 relative luminance on linear RGB.
#[inline]
fn luminance_bt709(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Photographic exposure value relative to 18% middle gray (`Y = 0.18 -> EV = 0.0`).
#[inline]
fn luminance_to_ev(y: f32) -> f32 {
    (y.max(1e-5) / 0.18).log2()
}

/// Analytical Troy Sobotka AgX view transform matching `prismx-render::tonemap_agx`
/// so perceptual CIEDE2000 contrast is evaluated in the actual output tone space.
fn tonemap_agx_linear(color_linear: [f32; 3]) -> [f32; 3] {
    let c = sanitize_rgb(color_linear);
    let agx_inset = Mat3::from_cols(
        Vec3::new(0.84247906, 0.04232824, 0.04237565),
        Vec3::new(0.07843360, 0.87846865, 0.07843360),
        Vec3::new(0.07922375, 0.07916613, 0.87914297),
    );
    let sub = agx_inset * Vec3::from_array(c);
    let min_ev = -12.47393f32;
    let max_ev = 4.02607f32;
    let clamped = sub.max(Vec3::splat(1e-5));
    let x = ((clamped.log2() - min_ev) / (max_ev - min_ev)).clamp(Vec3::ZERO, Vec3::ONE);
    let x2 = x * x;
    let x4 = x2 * x2;
    let processed = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - Vec3::splat(0.00232);
    let agx_outset = Mat3::from_cols(
        Vec3::new(1.1968790, -0.05289685, -0.05297164),
        Vec3::new(-0.09802088, 1.1519031, -0.09804345),
        Vec3::new(-0.09904864, -0.09911685, 1.1973530),
    );
    (agx_outset * processed)
        .clamp(Vec3::ZERO, Vec3::ONE)
        .to_array()
}

fn percentile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_lighting(
    _scene: &SceneDocument,
    objects: &[ResolvedObject],
    width: u32,
    height: u32,
    hdr_rgba: &[[f32; 4]],
    object_ids: &[u32],
    backend_used: &str,
    samples_used: u32,
    render_elapsed_ms: f64,
) -> LightingReport {
    let t0 = Instant::now();
    let total_pixels = (width as usize).saturating_mul(height as usize);
    let valid_pixels = total_pixels.min(hdr_rgba.len()).min(object_ids.len());

    let mut global_lums = Vec::with_capacity(valid_pixels);
    let mut global_agx = Vec::with_capacity(valid_pixels);
    let mut global_lum_sum = 0.0f64;
    let mut global_crushed = 0usize;
    let mut global_clipped = 0usize;

    // Map `ResolvedObject.index` -> slot in `objects`
    let max_obj_index = objects.iter().map(|o| o.index).max().unwrap_or(0);
    let mut index_to_slot = vec![usize::MAX; max_obj_index + 1];
    for (slot, obj) in objects.iter().enumerate() {
        if obj.index < index_to_slot.len() {
            index_to_slot[obj.index] = slot;
        }
    }

    let mut per_obj_pixels: Vec<Vec<usize>> = vec![Vec::new(); objects.len()];

    for px_idx in 0..valid_pixels {
        let rgb = sanitize_rgb([hdr_rgba[px_idx][0], hdr_rgba[px_idx][1], hdr_rgba[px_idx][2]]);
        let y = luminance_bt709(rgb);
        let agx = tonemap_agx_linear(rgb);

        global_lums.push(y);
        global_agx.push(agx);
        global_lum_sum += y as f64;
        if y < 0.005 {
            global_crushed += 1;
        }
        let max_agx = agx[0].max(agx[1]).max(agx[2]);
        if max_agx >= 0.97 || y >= 6.0 {
            global_clipped += 1;
        }

        let oid = object_ids[px_idx] as usize;
        if oid < index_to_slot.len() {
            let slot = index_to_slot[oid];
            if slot < per_obj_pixels.len() {
                per_obj_pixels[slot].push(px_idx);
            }
        }
    }

    let denom = valid_pixels.max(1) as f32;
    let mean_luminance = (global_lum_sum / valid_pixels.max(1) as f64) as f32;
    let mut sorted_global = global_lums.clone();
    sorted_global.sort_by(|a, b| a.total_cmp(b));
    let median_luminance = percentile_sorted(&sorted_global, 0.5);
    let p05_ev = luminance_to_ev(percentile_sorted(&sorted_global, 0.05));
    let p95_ev = luminance_to_ev(percentile_sorted(&sorted_global, 0.95));
    let mean_ev = luminance_to_ev(mean_luminance);
    let dynamic_range_stops = (p95_ev - p05_ev).max(0.0);
    let crushed_shadow_pct = 100.0 * global_crushed as f32 / denom;
    let clipped_highlight_pct = 100.0 * global_clipped as f32 / denom;

    let mut warnings = Vec::new();
    let mut object_summaries = Vec::new();

    let w_i = width as i32;
    let h_i = height as i32;
    let ring_radius: i32 = ((width.min(height) / 16) as i32).clamp(4, 12);

    for (slot, obj) in objects.iter().enumerate() {
        let px_list = &per_obj_pixels[slot];
        if px_list.is_empty() {
            continue;
        }

        let mut obj_lums = Vec::with_capacity(px_list.len());
        let mut obj_lum_sum = 0.0f64;
        let mut obj_agx_sum = [0.0f64; 3];
        let mut obj_crushed = 0usize;
        let mut obj_clipped = 0usize;

        let mut min_x = w_i;
        let mut max_x = 0i32;
        let mut min_y = h_i;
        let mut max_y = 0i32;

        for &px_idx in px_list {
            let y = global_lums[px_idx];
            let agx = global_agx[px_idx];
            obj_lums.push(y);
            obj_lum_sum += y as f64;
            obj_agx_sum[0] += agx[0] as f64;
            obj_agx_sum[1] += agx[1] as f64;
            obj_agx_sum[2] += agx[2] as f64;

            if y < 0.005 {
                obj_crushed += 1;
            }
            if agx[0].max(agx[1]).max(agx[2]) >= 0.97 || y >= 6.0 {
                obj_clipped += 1;
            }

            let px_x = (px_idx as i32) % w_i;
            let px_y = (px_idx as i32) / w_i;
            min_x = min_x.min(px_x);
            max_x = max_x.max(px_x);
            min_y = min_y.min(px_y);
            max_y = max_y.max(px_y);
        }

        let obj_count = px_list.len() as f32;
        let obj_mean_lum = (obj_lum_sum / obj_count as f64) as f32;
        let obj_mean_ev = luminance_to_ev(obj_mean_lum);
        obj_lums.sort_by(|a, b| a.total_cmp(b));
        let p10 = percentile_sorted(&obj_lums, 0.10);
        let p90 = percentile_sorted(&obj_lums, 0.90);
        let key_fill_ratio = (p90 / p10.max(1e-4)).clamp(1.0, 1000.0);
        let obj_crushed_pct = 100.0 * obj_crushed as f32 / obj_count;
        let obj_clipped_pct = 100.0 * obj_clipped as f32 / obj_count;

        let subj_agx = [
            (obj_agx_sum[0] / obj_count as f64) as f32,
            (obj_agx_sum[1] / obj_count as f64) as f32,
            (obj_agx_sum[2] / obj_count as f64) as f32,
        ];

        // Compute surrounding-ring background AgX color for perceptual CIEDE2000 contrast
        let bx0 = (min_x - ring_radius).max(0);
        let bx1 = (max_x + ring_radius).min(w_i - 1);
        let by0 = (min_y - ring_radius).max(0);
        let by1 = (max_y + ring_radius).min(h_i - 1);

        let mut bg_agx_sum = [0.0f64; 3];
        let mut bg_count = 0usize;
        for by in by0..=by1 {
            for bx in bx0..=bx1 {
                let idx = (by * w_i + bx) as usize;
                if idx < valid_pixels && object_ids[idx] as usize != obj.index {
                    let agx = global_agx[idx];
                    bg_agx_sum[0] += agx[0] as f64;
                    bg_agx_sum[1] += agx[1] as f64;
                    bg_agx_sum[2] += agx[2] as f64;
                    bg_count += 1;
                }
            }
        }
        // Fallback to any non-subject pixel if bounding box spans full screen
        if bg_count == 0 {
            for idx in 0..valid_pixels {
                if object_ids[idx] as usize != obj.index {
                    let agx = global_agx[idx];
                    bg_agx_sum[0] += agx[0] as f64;
                    bg_agx_sum[1] += agx[1] as f64;
                    bg_agx_sum[2] += agx[2] as f64;
                    bg_count += 1;
                }
            }
        }

        let contrast_delta_e = if bg_count > 0 {
            let bg_agx = [
                (bg_agx_sum[0] / bg_count as f64) as f32,
                (bg_agx_sum[1] / bg_count as f64) as f32,
                (bg_agx_sum[2] / bg_count as f64) as f32,
            ];
            let subj_lab: Lab = LinSrgb::new(subj_agx[0], subj_agx[1], subj_agx[2]).into_color();
            let bg_lab: Lab = LinSrgb::new(bg_agx[0], bg_agx[1], bg_agx[2]).into_color();
            subj_lab.difference(bg_lab).max(0.0)
        } else {
            100.0
        };

        // Actionable subject warnings (exclude flat support floors for directional contrast checks)
        if !obj.is_static_support {
            if obj_mean_ev < -2.2 || obj_crushed_pct > 55.0 {
                warnings.push(LightingWarning {
                    code: "UNDEREXPOSED".to_string(),
                    severity: "error".to_string(),
                    object_id: Some(obj.id.clone()),
                    message: format!(
                        "Subject '{}' is severely underexposed (mean EV {:.2}, {:.1}% crushed shadows). Increase key/fill intensity or exposure.",
                        obj.id, obj_mean_ev, obj_crushed_pct
                    ),
                });
            }
            if obj_clipped_pct > 25.0 || obj_mean_ev > 3.6 {
                warnings.push(LightingWarning {
                    code: "OVEREXPOSED".to_string(),
                    severity: "error".to_string(),
                    object_id: Some(obj.id.clone()),
                    message: format!(
                        "Subject '{}' has clipped highlights ({:.1}% clipped, mean EV {:.2}). Reduce key intensity or light power.",
                        obj.id, obj_clipped_pct, obj_mean_ev
                    ),
                });
            }
            if contrast_delta_e < 6.5 {
                warnings.push(LightingWarning {
                    code: "LOW_SUBJECT_CONTRAST".to_string(),
                    severity: "warn".to_string(),
                    object_id: Some(obj.id.clone()),
                    message: format!(
                        "Subject '{}' blends into its background (CIEDE2000 {:.1} < 6.5). Add a rim/back light or separate backdrop albedo.",
                        obj.id, contrast_delta_e
                    ),
                });
            }
            if px_list.len() >= 24 {
                if key_fill_ratio < 1.35 {
                    warnings.push(LightingWarning {
                        code: "FLAT_LIGHTING".to_string(),
                        severity: "warn".to_string(),
                        object_id: Some(obj.id.clone()),
                        message: format!(
                            "Subject '{}' has flat lighting (key/fill ratio {:.2} < 1.35). Add off-axis key light or lower ambient fill.",
                            obj.id, key_fill_ratio
                        ),
                    });
                } else if key_fill_ratio > 24.0 && p10 < 0.025 {
                    warnings.push(LightingWarning {
                        code: "HARSH_LIGHTING".to_string(),
                        severity: "warn".to_string(),
                        object_id: Some(obj.id.clone()),
                        message: format!(
                            "Subject '{}' has harsh shadows (key/fill ratio {:.1}x, p10 Y={:.4}). Add a soft fill light or larger emitter.",
                            obj.id, key_fill_ratio, p10
                        ),
                    });
                }
            }
        }

        object_summaries.push(ObjectLightingSummary {
            id: obj.id.clone(),
            is_static_support: obj.is_static_support,
            pixel_count: px_list.len() as u32,
            frame_coverage_pct: 100.0 * obj_count / denom,
            mean_luminance: obj_mean_lum,
            mean_ev: obj_mean_ev,
            p10_luminance: p10,
            p90_luminance: p90,
            key_fill_ratio,
            crushed_shadow_pct: obj_crushed_pct,
            clipped_highlight_pct: obj_clipped_pct,
            contrast_delta_e,
        });
    }

    // Global exposure sanity warnings if no subject already triggered them
    if mean_ev < -3.2 && !warnings.iter().any(|w| w.code == "UNDEREXPOSED") {
        warnings.push(LightingWarning {
            code: "UNDEREXPOSED".to_string(),
            severity: "error".to_string(),
            object_id: None,
            message: format!(
                "Frame is globally underexposed (mean EV {:.2}, {:.1}% crushed shadows).",
                mean_ev, crushed_shadow_pct
            ),
        });
    }
    if (clipped_highlight_pct > 25.0 || mean_ev > 3.6)
        && !warnings.iter().any(|w| w.code == "OVEREXPOSED")
    {
        warnings.push(LightingWarning {
            code: "OVEREXPOSED".to_string(),
            severity: "error".to_string(),
            object_id: None,
            message: format!(
                "Frame is globally overexposed ({:.1}% clipped highlights, mean EV {:.2}).",
                clipped_highlight_pct, mean_ev
            ),
        });
    }

    LightingReport {
        timing_ms: render_elapsed_ms + t0.elapsed().as_secs_f64() * 1000.0,
        resolution: [width, height],
        samples: samples_used,
        backend_used: backend_used.to_string(),
        mean_luminance,
        median_luminance,
        mean_ev,
        p05_ev,
        p95_ev,
        dynamic_range_stops,
        crushed_shadow_pct,
        clipped_highlight_pct,
        objects: object_summaries,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_geom::resolve_scene_objects;
    use prismx_ir::{GeometrySpec, SceneObject};

    fn make_two_object_scene() -> (SceneDocument, Vec<ResolvedObject>) {
        let mut scene = SceneDocument::default();
        scene.objects.push(SceneObject {
            id: "hero".to_string(),
            geometry: GeometrySpec::Sphere {
                radius: 0.5,
                segments: 12,
                rings: 8,
            },
            material: None,
            transform: Default::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        scene.objects.push(SceneObject {
            id: "floor".to_string(),
            geometry: GeometrySpec::Plane {
                width: 6.0,
                depth: 6.0,
            },
            material: None,
            transform: Default::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: true,
        });
        let objects = resolve_scene_objects(&scene, None).unwrap();
        (scene, objects)
    }

    #[test]
    fn negative_tests_detect_underexposed_overexposed_and_low_contrast() {
        let (scene, objects) = make_two_object_scene();
        let w = 64u32;
        let h = 36u32;
        let n = (w * h) as usize;

        // 1. Negative test: pitch-dark hero -> UNDEREXPOSED
        let mut rgba = vec![[0.25, 0.25, 0.25, 1.0]; n];
        let mut ids = vec![1u32; n];
        for y in 10..26 {
            for x in 24..40 {
                let idx = (y * w + x) as usize;
                rgba[idx] = [0.002, 0.002, 0.002, 1.0];
                ids[idx] = 0;
            }
        }
        let report_dark = analyze_lighting(&scene, &objects, w, h, &rgba, &ids, "cpu", 4, 1.0);
        assert!(
            report_dark
                .warnings
                .iter()
                .any(|w| w.code == "UNDEREXPOSED" && w.object_id.as_deref() == Some("hero")),
            "expected UNDEREXPOSED warning for hero, got {:?}",
            report_dark.warnings
        );

        // 2. Negative test: blown-out hero -> OVEREXPOSED
        for y in 10..26 {
            for x in 24..40 {
                let idx = (y * w + x) as usize;
                rgba[idx] = [25.0, 24.0, 23.0, 1.0];
            }
        }
        let report_bright = analyze_lighting(&scene, &objects, w, h, &rgba, &ids, "cpu", 4, 1.0);
        assert!(
            report_bright
                .warnings
                .iter()
                .any(|w| w.code == "OVEREXPOSED" && w.object_id.as_deref() == Some("hero")),
            "expected OVEREXPOSED warning for hero, got {:?}",
            report_bright.warnings
        );

        // 3. Negative test: hero matches background color -> LOW_SUBJECT_CONTRAST & FLAT_LIGHTING
        let mut flat_rgba = vec![[0.35, 0.22, 0.18, 1.0]; n];
        for y in 10..26 {
            for x in 24..40 {
                let idx = (y * w + x) as usize;
                flat_rgba[idx] = [0.355, 0.222, 0.182, 1.0];
            }
        }
        let report_flat =
            analyze_lighting(&scene, &objects, w, h, &flat_rgba, &ids, "cpu", 4, 1.0);
        assert!(
            report_flat
                .warnings
                .iter()
                .any(|w| w.code == "LOW_SUBJECT_CONTRAST" && w.object_id.as_deref() == Some("hero")),
            "expected LOW_SUBJECT_CONTRAST, got {:?}",
            report_flat.warnings
        );
        assert!(
            report_flat
                .warnings
                .iter()
                .any(|w| w.code == "FLAT_LIGHTING" && w.object_id.as_deref() == Some("hero")),
            "expected FLAT_LIGHTING, got {:?}",
            report_flat.warnings
        );
    }

    #[test]
    fn positive_test_well_lit_subject_clears_warnings_and_reports_delta_e() {
        let (scene, objects) = make_two_object_scene();
        let w = 64u32;
        let h = 36u32;
        let n = (w * h) as usize;

        let mut rgba = vec![[0.06, 0.07, 0.09, 1.0]; n];
        let mut ids = vec![1u32; n];
        for y in 10..26 {
            for x in 24..40 {
                let idx = (y * w + x) as usize;
                // Smooth shading gradient from key side (x=40) to fill side (x=24) -> key/fill ~ 4.5x
                let t = (x - 24) as f32 / 15.0;
                let intensity = 0.14 + 0.56 * t;
                rgba[idx] = [intensity, intensity * 0.65, intensity * 0.35, 1.0];
                ids[idx] = 0;
            }
        }
        let report = analyze_lighting(&scene, &objects, w, h, &rgba, &ids, "gpu", 4, 2.5);
        assert!(
            report.warnings.is_empty(),
            "expected zero warnings for balanced studio hero, got {:?}",
            report.warnings
        );
        let hero = report.objects.iter().find(|o| o.id == "hero").unwrap();
        assert!(hero.key_fill_ratio > 2.0 && hero.key_fill_ratio < 10.0);
        assert!(hero.contrast_delta_e > 15.0);
        assert!(hero.mean_ev > -1.0 && hero.mean_ev < 2.0);
    }
}
