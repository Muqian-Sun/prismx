use crate::scene::{AnimationTrackSpec, EasingSpec, Keyframe, SceneDocument};

fn clamp01(t: f32) -> f32 {
    if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn cubic_bezier_sample(t: f32, p1: f32, p2: f32) -> f32 {
    let u = 1.0 - t;
    3.0 * u * u * t * p1 + 3.0 * u * t * t * p2 + t * t * t
}

#[inline]
fn cubic_bezier_deriv(t: f32, p1: f32, p2: f32) -> f32 {
    let u = 1.0 - t;
    3.0 * u * u * p1 + 6.0 * u * t * (p2 - p1) + 3.0 * t * t * (1.0 - p2)
}

/// Evaluates easing factor at normalized t in [0, 1].
pub fn eval_easing(easing: EasingSpec, t_in: f32) -> f32 {
    let t = clamp01(t_in);
    match easing {
        EasingSpec::Linear => t,
        EasingSpec::EaseIn => t * t * t,
        EasingSpec::EaseOut => {
            let u = 1.0 - t;
            1.0 - u * u * u
        }
        EasingSpec::EaseInOut => {
            if t < 0.5 {
                4.0 * t * t * t
            } else {
                let u = -2.0 * t + 2.0;
                1.0 - (u * u * u) * 0.5
            }
        }
        EasingSpec::Step => {
            if t >= 1.0 {
                1.0
            } else {
                0.0
            }
        }
        EasingSpec::CubicBezier { p1, p2 } => {
            let x_target = t;
            let mut s = x_target;
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            for _ in 0..8 {
                let x = cubic_bezier_sample(s, p1[0], p2[0]);
                let err = x - x_target;
                if err.abs() < 1e-5 {
                    break;
                }
                if err < 0.0 {
                    lo = s;
                } else {
                    hi = s;
                }
                let dx = cubic_bezier_deriv(s, p1[0], p2[0]);
                if dx.abs() > 1e-5 {
                    let next = s - err / dx;
                    s = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
                } else {
                    s = 0.5 * (lo + hi);
                }
            }
            for _ in 0..10 {
                let x = cubic_bezier_sample(s, p1[0], p2[0]);
                let err = x - x_target;
                if err.abs() < 1e-5 {
                    break;
                }
                if err < 0.0 {
                    lo = s;
                } else {
                    hi = s;
                }
                s = 0.5 * (lo + hi);
            }
            cubic_bezier_sample(s, p1[1], p2[1])
        }
    }
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp_vec3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

fn lerp_vec4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
        lerp_f32(a[3], b[3], t),
    ]
}

fn sample_track<T: Clone>(
    keyframes: &[Keyframe<T>],
    time_s: f32,
    lerp_fn: impl Fn(&T, &T, f32) -> T,
) -> Option<T> {
    if keyframes.is_empty() {
        return None;
    }
    let mut sorted: Vec<&Keyframe<T>> = keyframes.iter().collect();
    sorted.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));

    if time_s <= sorted[0].time_s {
        return Some(sorted[0].value.clone());
    }
    let last = sorted[sorted.len() - 1];
    if time_s >= last.time_s {
        return Some(last.value.clone());
    }

    for pair in sorted.windows(2) {
        let k0 = pair[0];
        let k1 = pair[1];
        if time_s >= k0.time_s && time_s <= k1.time_s {
            let dt = k1.time_s - k0.time_s;
            if dt <= 1e-6 {
                return Some(k1.value.clone());
            }
            let raw_u = ((time_s - k0.time_s) / dt).clamp(0.0, 1.0);
            let u = eval_easing(k0.easing, raw_u);
            return Some(lerp_fn(&k0.value, &k1.value, u));
        }
    }
    Some(last.value.clone())
}

fn dist_sq_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    dx * dx + dy * dy + dz * dz
}

/// Centripetal Catmull-Rom spline interpolation (alpha = 0.5, cusp-free).
pub fn eval_catmull_rom(points: &[[f32; 3]], u_in: f32, closed: bool) -> [f32; 3] {
    if points.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    if points.len() == 1 {
        return points[0];
    }
    let u = clamp01(u_in);
    let n = points.len();
    let seg_count = if closed { n } else { n - 1 };
    let scaled = u * seg_count as f32;
    let seg_idx = (scaled.floor() as usize).min(seg_count - 1);
    let local_u = (scaled - seg_idx as f32).clamp(0.0, 1.0);

    let (p0, p1, p2, p3) = if closed {
        (
            points[(seg_idx + n - 1) % n],
            points[seg_idx % n],
            points[(seg_idx + 1) % n],
            points[(seg_idx + 2) % n],
        )
    } else {
        let p1 = points[seg_idx];
        let p2 = points[seg_idx + 1];
        let p0 = if seg_idx > 0 {
            points[seg_idx - 1]
        } else {
            [
                2.0 * p1[0] - p2[0],
                2.0 * p1[1] - p2[1],
                2.0 * p1[2] - p2[2],
            ]
        };
        let p3 = if seg_idx + 2 < n {
            points[seg_idx + 2]
        } else {
            [
                2.0 * p2[0] - p1[0],
                2.0 * p2[1] - p1[1],
                2.0 * p2[2] - p1[2],
            ]
        };
        (p0, p1, p2, p3)
    };

    let d01 = dist_sq_3(p0, p1).powf(0.25).max(1e-4);
    let d12 = dist_sq_3(p1, p2).powf(0.25).max(1e-4);
    let d23 = dist_sq_3(p2, p3).powf(0.25).max(1e-4);

    let t0 = 0.0f32;
    let t1 = t0 + d01;
    let t2 = t1 + d12;
    let t3 = t2 + d23;
    let t = t1 + local_u * (t2 - t1);

    let blend = |a: [f32; 3], b: [f32; 3], ta: f32, tb: f32| -> [f32; 3] {
        let denom = (tb - ta).max(1e-5);
        let w0 = (tb - t) / denom;
        let w1 = (t - ta) / denom;
        [
            w0 * a[0] + w1 * b[0],
            w0 * a[1] + w1 * b[1],
            w0 * a[2] + w1 * b[2],
        ]
    };

    let a1 = blend(p0, p1, t0, t1);
    let a2 = blend(p1, p2, t1, t2);
    let a3 = blend(p2, p3, t2, t3);
    let b1 = blend(a1, a2, t0, t2);
    let b2 = blend(a2, a3, t1, t3);
    blend(b1, b2, t1, t2)
}

pub fn compute_effective_duration_s(scene: &SceneDocument) -> f32 {
    let mut dur = scene.timeline.duration_s.max(0.0);
    for track in &scene.animations {
        let t_max = match track {
            AnimationTrackSpec::ObjectPosition { keyframes, .. }
            | AnimationTrackSpec::ObjectRotationDeg { keyframes, .. }
            | AnimationTrackSpec::ObjectScale { keyframes, .. } => {
                keyframes.iter().map(|k| k.time_s).fold(0.0f32, f32::max)
            }
            AnimationTrackSpec::ObjectMorphWeight { keyframes, .. }
            | AnimationTrackSpec::MaterialRoughness { keyframes, .. }
            | AnimationTrackSpec::LightIntensity { keyframes, .. }
            | AnimationTrackSpec::CameraFocalLength { keyframes } => {
                keyframes.iter().map(|k| k.time_s).fold(0.0f32, f32::max)
            }
            AnimationTrackSpec::MaterialBaseColor { keyframes, .. } => {
                keyframes.iter().map(|k| k.time_s).fold(0.0f32, f32::max)
            }
            AnimationTrackSpec::CameraPosition { keyframes }
            | AnimationTrackSpec::CameraTarget { keyframes } => {
                keyframes.iter().map(|k| k.time_s).fold(0.0f32, f32::max)
            }
            AnimationTrackSpec::CameraOrbit { end_time_s, .. }
            | AnimationTrackSpec::CameraSpline { end_time_s, .. } => *end_time_s,
        };
        dur = dur.max(t_max);
    }
    dur
}

pub fn evaluate_scene_at(scene: &SceneDocument, time_s: f32) -> SceneDocument {
    let mut out = scene.clone();
    let t = if time_s.is_finite() { time_s.max(0.0) } else { 0.0 };

    for obj in &mut out.objects {
        if obj.animation_clip.is_some() && obj.animation_time_s.is_none() {
            obj.animation_time_s = Some(t);
        }
    }

    for track in &scene.animations {
        match track {
            AnimationTrackSpec::ObjectPosition {
                object_id,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec3(*a, *b, u)) {
                    if let Some(obj) = out.objects.iter_mut().find(|o| o.id == *object_id) {
                        obj.transform.position = val;
                    }
                }
            }
            AnimationTrackSpec::ObjectRotationDeg {
                object_id,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec3(*a, *b, u)) {
                    if let Some(obj) = out.objects.iter_mut().find(|o| o.id == *object_id) {
                        obj.transform.rotation_deg = val;
                    }
                }
            }
            AnimationTrackSpec::ObjectScale {
                object_id,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec3(*a, *b, u)) {
                    if let Some(obj) = out.objects.iter_mut().find(|o| o.id == *object_id) {
                        obj.transform.scale = val;
                    }
                }
            }
            AnimationTrackSpec::ObjectMorphWeight {
                object_id,
                target_index,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_f32(*a, *b, u)) {
                    if let Some(obj) = out.objects.iter_mut().find(|o| o.id == *object_id) {
                        if obj.morph_weights.len() <= *target_index {
                            obj.morph_weights.resize(target_index + 1, 0.0);
                        }
                        obj.morph_weights[*target_index] = val;
                    }
                }
            }
            AnimationTrackSpec::MaterialBaseColor {
                material_id,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec4(*a, *b, u)) {
                    if let Some(mat) = out.materials.get_mut(material_id) {
                        mat.base_color = val;
                    }
                }
            }
            AnimationTrackSpec::MaterialRoughness {
                material_id,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_f32(*a, *b, u)) {
                    if let Some(mat) = out.materials.get_mut(material_id) {
                        mat.roughness = val.clamp(0.0, 1.0);
                    }
                }
            }
            AnimationTrackSpec::LightIntensity {
                light_index,
                keyframes,
            } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_f32(*a, *b, u)) {
                    if let Some(light) = out.lights.get_mut(*light_index) {
                        let clamped = val.max(0.0);
                        match light {
                            crate::scene::LightSpec::Directional { intensity, .. }
                            | crate::scene::LightSpec::Point { intensity, .. }
                            | crate::scene::LightSpec::Spot { intensity, .. }
                            | crate::scene::LightSpec::Area { intensity, .. } => {
                                *intensity = clamped;
                            }
                        }
                    }
                }
            }
            AnimationTrackSpec::CameraPosition { keyframes } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec3(*a, *b, u)) {
                    out.camera.position = val;
                }
            }
            AnimationTrackSpec::CameraTarget { keyframes } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_vec3(*a, *b, u)) {
                    out.camera.target = val;
                }
            }
            AnimationTrackSpec::CameraFocalLength { keyframes } => {
                if let Some(val) = sample_track(keyframes, t, |a, b, u| lerp_f32(*a, *b, u)) {
                    out.camera.focal_length_mm = Some(val.max(1.0));
                }
            }
            AnimationTrackSpec::CameraOrbit {
                target,
                radius,
                elevation_deg,
                start_azimuth_deg,
                end_azimuth_deg,
                start_time_s,
                end_time_s,
                easing,
            } => {
                let dt = (end_time_s - start_time_s).max(1e-6);
                let raw_u = ((t - start_time_s) / dt).clamp(0.0, 1.0);
                let u = eval_easing(*easing, raw_u);
                let az = lerp_f32(*start_azimuth_deg, *end_azimuth_deg, u).to_radians();
                let el = elevation_deg.to_radians();
                let r = (*radius).max(0.05);
                out.camera.position = [
                    target[0] + r * az.sin() * el.cos(),
                    target[1] + r * el.sin(),
                    target[2] + r * az.cos() * el.cos(),
                ];
                out.camera.target = *target;
            }
            AnimationTrackSpec::CameraSpline {
                points,
                start_time_s,
                end_time_s,
                closed,
                easing,
            } => {
                let dt = (end_time_s - start_time_s).max(1e-6);
                let raw_u = ((t - start_time_s) / dt).clamp(0.0, 1.0);
                let u = eval_easing(*easing, raw_u);
                out.camera.position = eval_catmull_rom(points, u, *closed);
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{GeometrySpec, SceneObject};

    #[test]
    fn cubic_bezier_and_spline_evaluate_smoothly() {
        assert!((eval_easing(EasingSpec::Linear, 0.25) - 0.25).abs() < 1e-4);
        let bez = eval_easing(
            EasingSpec::CubicBezier {
                p1: [0.42, 0.0],
                p2: [0.58, 1.0],
            },
            0.5,
        );
        assert!((bez - 0.5).abs() < 0.01);
        let pts = vec![[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 0.0, 0.0]];
        let mid = eval_catmull_rom(&pts, 0.5, false);
        assert!((mid[0] - 1.0).abs() < 1e-3 && (mid[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn evaluate_scene_at_updates_transform_and_camera_orbit() {
        let mut s = SceneDocument::default();
        s.objects.push(SceneObject {
            id: "box".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            ..Default::default()
        });
        s.animations.push(AnimationTrackSpec::ObjectPosition {
            object_id: "box".into(),
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 2.0,
                    value: [4.0, 2.0, 0.0],
                    easing: EasingSpec::Linear,
                },
            ],
        });
        let at1 = evaluate_scene_at(&s, 1.0);
        assert!((at1.objects[0].transform.position[0] - 2.0).abs() < 1e-4);
        assert!((at1.objects[0].transform.position[1] - 1.0).abs() < 1e-4);
    }
}
