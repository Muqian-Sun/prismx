use crate::framing::inspect_framing;
use crate::spatial::inspect_spatial;
use glam::Vec3;
use prismx_geom::{build_world_bvh, resolve_scene_objects};
use prismx_ir::{compute_effective_duration_s, evaluate_scene_at, SceneDocument};
use prismx_physics::solve_scene_constraints;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineIssueInterval {
    pub code: String,
    pub severity: String,
    pub start_frame: u32,
    pub end_frame: u32,
    pub start_time_s: f32,
    pub end_time_s: f32,
    pub object_ids: Vec<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineReport {
    pub timing_ms: f64,
    pub fps: f32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub frame_step: u32,
    pub frames_evaluated: u32,
    pub peak_collision_mm: f32,
    pub min_visibility_pct: f32,
    pub peak_camera_accel: f32,
    pub intervals: Vec<TimelineIssueInterval>,
}

struct FrameEval {
    frame: u32,
    time_s: f32,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    collisions: Vec<(Vec<String>, f32)>,
    floating: Vec<String>,
    out_of_frame: Vec<String>,
    edge_clipped: Vec<(String, Vec<String>)>,
    subject_vis: HashMap<String, f32>,
    min_vis: f32,
}

pub fn inspect_timeline(
    scene: &SceneDocument,
    start_frame: u32,
    end_frame_opt: Option<u32>,
    fps_override: Option<f32>,
    frame_step: u32,
    ray_grid_w: u32,
    ray_grid_h: u32,
) -> Result<TimelineReport, String> {
    let t0 = Instant::now();
    let fps = fps_override.unwrap_or(scene.timeline.fps).clamp(1.0, 240.0);
    let step = frame_step.max(1);
    let eff_dur = compute_effective_duration_s(scene);
    let default_end = (eff_dur * fps).round().max(start_frame as f32) as u32;
    let end_frame = end_frame_opt.unwrap_or(default_end).max(start_frame);

    let frames: Vec<u32> = (start_frame..=end_frame).step_by(step as usize).collect();

    let eval_results: Vec<Result<FrameEval, String>> = frames
        .into_par_iter()
        .map(|f| {
            let time_s = f as f32 / fps;
            let eval_scene = evaluate_scene_at(scene, time_s);
            let mut objects = resolve_scene_objects(&eval_scene, None)
                .map_err(|e| format!("frame {f} geometry error: {e}"))?;
            solve_scene_constraints(&eval_scene, &mut objects)
                .map_err(|e| format!("frame {f} constraint error: {e}"))?;

            let spatial = inspect_spatial(&eval_scene, &objects);
            let bvh = build_world_bvh(&objects, &BTreeMap::new());
            let framing = inspect_framing(&eval_scene, &objects, &bvh, ray_grid_w, ray_grid_h);

            let mut collisions = Vec::new();
            for col in &spatial.collisions {
                let mut pair = vec![col.object_a.clone(), col.object_b.clone()];
                pair.sort();
                collisions.push((pair, col.penetration_depth_mm));
            }

            let mut floating = Vec::new();
            for sup in &spatial.objects {
                if matches!(sup.support_status, prismx_physics::SupportStatus::Floating) {
                    floating.push(sup.id.clone());
                }
            }

            let static_ids: HashMap<&str, bool> = eval_scene
                .objects
                .iter()
                .map(|o| (o.id.as_str(), o.is_static_support))
                .collect();

            let mut out_of_frame = Vec::new();
            let mut edge_clipped = Vec::new();
            let mut subject_vis = HashMap::new();
            let mut min_vis = 100.0f32;

            for obj_f in &framing.objects {
                let base_id = obj_f.id.split('#').next().unwrap_or(obj_f.id.as_str());
                if static_ids.get(base_id).copied().unwrap_or(false) {
                    continue;
                }
                if !obj_f.in_frustum {
                    out_of_frame.push(obj_f.id.clone());
                } else if !obj_f.clipped_edges.is_empty() {
                    edge_clipped.push((obj_f.id.clone(), obj_f.clipped_edges.clone()));
                }
                subject_vis.insert(obj_f.id.clone(), obj_f.visibility_pct);
                min_vis = min_vis.min(obj_f.visibility_pct);
            }

            let cam_pos = Vec3::from_array(eval_scene.camera.position);
            let cam_fwd = (Vec3::from_array(eval_scene.camera.target) - cam_pos).normalize_or_zero();

            Ok(FrameEval {
                frame: f,
                time_s,
                cam_pos,
                cam_fwd,
                collisions,
                floating,
                out_of_frame,
                edge_clipped,
                subject_vis,
                min_vis,
            })
        })
        .collect();

    let mut samples = Vec::with_capacity(eval_results.len());
    for res in eval_results {
        samples.push(res?);
    }

    let mut intervals: Vec<TimelineIssueInterval> = Vec::new();
    let mut peak_collision_mm = 0.0f32;
    let mut min_visibility_pct = 100.0f32;
    let mut peak_camera_accel = 0.0f32;

    for s in &samples {
        for &(_, pen) in &s.collisions {
            peak_collision_mm = peak_collision_mm.max(pen);
        }
        min_visibility_pct = min_visibility_pct.min(s.min_vis);
    }

    // Aggregate contiguous active intervals by (code, object_ids)
    let mut active: BTreeMap<(String, Vec<String>), TimelineIssueInterval> = BTreeMap::new();

    for s in &samples {
        let mut present: BTreeMap<(String, Vec<String>), (String, String)> = BTreeMap::new();

        for (pair, pen_mm) in &s.collisions {
            present.insert(
                ("COLLISION_INTERVAL".to_string(), pair.clone()),
                (
                    "error".to_string(),
                    format!(
                        "Objects '{}' collide (peak penetration {:.1}mm)",
                        pair.join("' & '"),
                        pen_mm
                    ),
                ),
            );
        }
        for oid in &s.floating {
            present.insert(
                ("FLOATING_INTERVAL".to_string(), vec![oid.clone()]),
                (
                    "warn".to_string(),
                    format!("Object '{oid}' floats above its support surface"),
                ),
            );
        }
        for oid in &s.out_of_frame {
            present.insert(
                ("OUT_OF_FRAME_INTERVAL".to_string(), vec![oid.clone()]),
                (
                    "warn".to_string(),
                    format!("Subject '{oid}' exits the camera frustum"),
                ),
            );
        }
        for (oid, edges) in &s.edge_clipped {
            present.insert(
                ("EDGE_CLIPPED_INTERVAL".to_string(), vec![oid.clone()]),
                (
                    "warn".to_string(),
                    format!("Subject '{oid}' clips frame edge(s): {}", edges.join(", ")),
                ),
            );
        }

        let keys_to_close: Vec<(String, Vec<String>)> = active
            .keys()
            .filter(|k| !present.contains_key(*k))
            .cloned()
            .collect();
        for k in keys_to_close {
            if let Some(closed) = active.remove(&k) {
                intervals.push(closed);
            }
        }

        for ((code, ids), (severity, msg)) in present {
            active
                .entry((code.clone(), ids.clone()))
                .and_modify(|iv| {
                    iv.end_frame = s.frame;
                    iv.end_time_s = s.time_s;
                })
                .or_insert_with(|| TimelineIssueInterval {
                    code,
                    severity,
                    start_frame: s.frame,
                    end_frame: s.frame,
                    start_time_s: s.time_s,
                    end_time_s: s.time_s,
                    object_ids: ids,
                    message: msg,
                });
        }
    }
    for (_, rem) in active {
        intervals.push(rem);
    }

    // Transient occlusion visibility drops (>= 25 percentage points)
    for pair in samples.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        for (oid, &vis_b) in &b.subject_vis {
            if let Some(&vis_a) = a.subject_vis.get(oid) {
                let drop = vis_a - vis_b;
                if drop >= 25.0 {
                    intervals.push(TimelineIssueInterval {
                        code: "OCCLUSION_SPIKE".to_string(),
                        severity: "warn".to_string(),
                        start_frame: a.frame,
                        end_frame: b.frame,
                        start_time_s: a.time_s,
                        end_time_s: b.time_s,
                        object_ids: vec![oid.clone()],
                        message: format!(
                            "Subject '{oid}' visibility dropped by {:.1}% ({:.1}% -> {:.1}%)",
                            drop, vis_a, vis_b
                        ),
                    });
                }
            }
        }
    }

    // Camera jerk / teleport spikes
    for tri in samples.windows(3) {
        let (a, b, c) = (&tri[0], &tri[1], &tri[2]);
        let dt_ab = (b.time_s - a.time_s).max(1e-4);
        let dt_bc = (c.time_s - b.time_s).max(1e-4);
        let dt_mid = 0.5 * (dt_ab + dt_bc);
        let v_ab = (b.cam_pos - a.cam_pos) / dt_ab;
        let v_bc = (c.cam_pos - b.cam_pos) / dt_bc;
        let accel = (v_bc - v_ab).length() / dt_mid;
        peak_camera_accel = peak_camera_accel.max(accel);

        let ang_ab = a.cam_fwd.dot(b.cam_fwd).clamp(-1.0, 1.0).acos().to_degrees();
        let ang_bc = b.cam_fwd.dot(c.cam_fwd).clamp(-1.0, 1.0).acos().to_degrees();
        if accel > 60.0 || ang_ab > 35.0 || ang_bc > 35.0 {
            intervals.push(TimelineIssueInterval {
                code: "CAMERA_JERK_SPIKE".to_string(),
                severity: "warn".to_string(),
                start_frame: a.frame,
                end_frame: c.frame,
                start_time_s: a.time_s,
                end_time_s: c.time_s,
                object_ids: Vec::new(),
                message: format!(
                    "Abrupt camera motion detected around frame {} (accel {:.1} m/s^2, max rot step {:.1} deg)",
                    b.frame,
                    accel,
                    ang_ab.max(ang_bc)
                ),
            });
        }
    }

    intervals.sort_by(|a, b| {
        a.start_frame
            .cmp(&b.start_frame)
            .then_with(|| a.code.cmp(&b.code))
    });

    Ok(TimelineReport {
        timing_ms: t0.elapsed().as_secs_f64() * 1000.0,
        fps,
        start_frame,
        end_frame,
        frame_step: step,
        frames_evaluated: samples.len() as u32,
        peak_collision_mm,
        min_visibility_pct,
        peak_camera_accel,
        intervals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_ir::{AnimationTrackSpec, CameraSpec, EasingSpec, GeometrySpec, Keyframe, SceneObject, TimelineSpec, TransformSpec};

    #[test]
    fn negative_and_positive_timeline_inspection_detects_collision_out_of_frame_and_camera_snap() {
        let mut scene = SceneDocument {
            timeline: TimelineSpec {
                fps: 24.0,
                duration_s: 1.0,
            },
            camera: CameraSpec {
                position: [0.0, 1.0, 6.0],
                target: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        };
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane {
                width: 30.0,
                depth: 30.0,
            },
            is_static_support: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "pillar".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            transform: TransformSpec {
                position: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "mover".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            transform: TransformSpec {
                position: [-3.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });

        // Mover passes directly through pillar around frames 8..=12, then flies out of frame at 18..=24
        scene.animations.push(AnimationTrackSpec::ObjectPosition {
            object_id: "mover".into(),
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [-2.0, 0.5, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 10.0 / 24.0,
                    value: [0.0, 0.5, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 15.0 / 24.0,
                    value: [2.0, 0.5, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 20.0 / 24.0,
                    value: [14.0, 0.5, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 1.0,
                    value: [14.0, 0.5, 0.0],
                    easing: EasingSpec::Linear,
                },
            ],
        });
        // Camera teleports abruptly at frame 15
        scene.animations.push(AnimationTrackSpec::CameraPosition {
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [0.0, 1.0, 6.0],
                    easing: EasingSpec::Step,
                },
                Keyframe {
                    time_s: 15.0 / 24.0,
                    value: [6.0, 3.0, 6.0],
                    easing: EasingSpec::Step,
                },
            ],
        });

        let bad_rep = inspect_timeline(&scene, 0, Some(24), None, 1, 64, 36).unwrap();
        let col_iv = bad_rep
            .intervals
            .iter()
            .find(|iv| iv.code == "COLLISION_INTERVAL")
            .expect("expected COLLISION_INTERVAL");
        assert!(col_iv.start_frame <= 10 && col_iv.end_frame >= 10, "{col_iv:?}");

        let oof_iv = bad_rep
            .intervals
            .iter()
            .find(|iv| iv.code == "OUT_OF_FRAME_INTERVAL" && iv.object_ids == vec!["mover"])
            .expect("expected OUT_OF_FRAME_INTERVAL");
        assert!(oof_iv.start_frame <= 20 && oof_iv.end_frame >= 20, "{oof_iv:?}");

        let jerk_iv = bad_rep
            .intervals
            .iter()
            .find(|iv| iv.code == "CAMERA_JERK_SPIKE")
            .expect("expected CAMERA_JERK_SPIKE");
        assert!(jerk_iv.start_frame <= 15 && jerk_iv.end_frame >= 15, "{jerk_iv:?}");

        // Positive fix: keep mover cleanly to the right of pillar inside frame + smooth camera move
        scene.animations.clear();
        scene.animations.push(AnimationTrackSpec::ObjectPosition {
            object_id: "mover".into(),
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [1.3, 0.5, 0.0],
                    easing: EasingSpec::EaseInOut,
                },
                Keyframe {
                    time_s: 1.0,
                    value: [2.4, 0.5, 0.0],
                    easing: EasingSpec::EaseInOut,
                },
            ],
        });
        scene.animations.push(AnimationTrackSpec::CameraPosition {
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [-0.5, 1.2, 6.5],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 1.0,
                    value: [0.5, 1.2, 6.5],
                    easing: EasingSpec::Linear,
                },
            ],
        });

        let good_rep = inspect_timeline(&scene, 0, Some(24), None, 1, 64, 36).unwrap();
        assert!(
            good_rep.intervals.is_empty(),
            "expected zero warnings after fixing paths, got {:?}",
            good_rep.intervals
        );
    }
}
