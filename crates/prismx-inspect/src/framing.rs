use glam::{Vec3, Vec4};
use prismx_geom::{ResolvedObject, SceneBvh};
use prismx_ir::SceneDocument;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OccluderInfo {
    pub id: String,
    pub occluded_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectFramingSummary {
    pub id: String,
    pub in_frustum: bool,
    /// Normalized [0,1]x[0,1] top-left screen bbox: [min_x, min_y, max_x, max_y]
    pub screen_bbox: Option<[f32; 4]>,
    pub clipped_edges: Vec<String>,
    pub clipped_area_pct: f32,
    pub frame_coverage_pct: f32,
    pub visibility_pct: f32,
    pub occluders: Vec<OccluderInfo>,
    pub facing_camera_deg: f32,
    pub distance_to_camera_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FramingWarning {
    pub code: String,
    pub severity: String,
    pub object_id: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FramingReport {
    pub timing_ms: f64,
    pub resolution: [u32; 2],
    pub ray_grid: [u32; 2],
    pub objects: Vec<ObjectFramingSummary>,
    pub warnings: Vec<FramingWarning>,
}

struct RayAccum {
    visible_rays: Vec<u32>,
    potential_rays: Vec<u32>,
    /// Flat (obj_count * obj_count): occluder_hits[subject * n + occluder]
    occluder_hits: Vec<u32>,
}

impl RayAccum {
    fn new(n: usize) -> Self {
        Self {
            visible_rays: vec![0; n],
            potential_rays: vec![0; n],
            occluder_hits: vec![0; n * n],
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.visible_rays.iter_mut().zip(other.visible_rays) {
            *a += b;
        }
        for (a, b) in self.potential_rays.iter_mut().zip(other.potential_rays) {
            *a += b;
        }
        for (a, b) in self.occluder_hits.iter_mut().zip(other.occluder_hits) {
            *a += b;
        }
        self
    }
}

pub fn inspect_framing(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    bvh: &SceneBvh,
    ray_grid_w: u32,
    ray_grid_h: u32,
) -> FramingReport {
    let t0 = Instant::now();
    let gw = ray_grid_w.clamp(16, 640);
    let gh = ray_grid_h.clamp(9, 360);
    let total_rays = (gw * gh) as f32;
    let n_obj = objects.len();

    let cam_pos = Vec3::from_array(scene.camera.position);
    let cam_target = Vec3::from_array(scene.camera.target);
    let cam_up_hint = Vec3::from_array(scene.camera.up).normalize_or_zero();
    let forward = (cam_target - cam_pos).normalize_or_zero();
    let right = forward.cross(cam_up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = scene.width as f32 / scene.height.max(1) as f32;
    let tan_half_fov = (scene.camera.fov_y_deg.to_radians() * 0.5).tan();

    let accum = (0..gh)
        .into_par_iter()
        .fold(
            || RayAccum::new(n_obj),
            |mut acc, iy| {
                let v = 1.0 - ((iy as f32 + 0.5) / gh as f32) * 2.0;
                for ix in 0..gw {
                    let u = ((ix as f32 + 0.5) / gw as f32) * 2.0 - 1.0;
                    let dir =
                        (forward + right * (u * tan_half_fov * aspect) + up * (v * tan_half_fov))
                            .normalize();
                    let hits = bvh.trace_all_objects(
                        cam_pos.to_array(),
                        dir.to_array(),
                        scene.camera.near,
                        scene.camera.far,
                    );
                    if let Some(&(first_obj, _)) = hits.first() {
                        let first_idx = first_obj as usize;
                        if first_idx < n_obj {
                            acc.visible_rays[first_idx] += 1;
                            acc.potential_rays[first_idx] += 1;
                            for &(other_obj, _) in hits.iter().skip(1) {
                                let other_idx = other_obj as usize;
                                if other_idx < n_obj {
                                    acc.potential_rays[other_idx] += 1;
                                    acc.occluder_hits[other_idx * n_obj + first_idx] += 1;
                                }
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(|| RayAccum::new(n_obj), |a, b| a.merge(b));

    let view = scene.camera.view_matrix();
    let proj = scene.camera.projection_matrix(aspect);
    let view_proj = proj * view;

    let mut summaries = Vec::with_capacity(n_obj);
    let mut warnings = Vec::new();

    for (idx, obj) in objects.iter().enumerate() {
        let center = Vec3::from_array(obj.world_aabb.center());
        let to_cam = (cam_pos - center).normalize_or_zero();
        let dist_m = (cam_pos - center).length();
        let fwd = obj.world_forward_dir();
        let facing_deg = fwd.dot(to_cam).clamp(-1.0, 1.0).acos().to_degrees();

        if !obj.visible {
            summaries.push(ObjectFramingSummary {
                id: obj.id.clone(),
                in_frustum: false,
                screen_bbox: None,
                clipped_edges: Vec::new(),
                clipped_area_pct: 0.0,
                frame_coverage_pct: 0.0,
                visibility_pct: 0.0,
                occluders: Vec::new(),
                facing_camera_deg: facing_deg,
                distance_to_camera_m: dist_m,
            });
            continue;
        }

        // Gather sample points in world space: 8 AABB corners + up to 64 sampled mesh vertices
        let mut sample_pts: Vec<Vec3> = obj
            .world_aabb
            .corners()
            .into_iter()
            .map(Vec3::from_array)
            .collect();
        let vcount = obj.local_mesh.positions.len();
        if vcount > 0 {
            let step = (vcount / 64).max(1);
            for p in obj.local_mesh.positions.iter().step_by(step) {
                sample_pts.push(obj.model_matrix.transform_point3(Vec3::from_array(*p)));
            }
        }

        let mut min_sx = f32::INFINITY;
        let mut min_sy = f32::INFINITY;
        let mut max_sx = f32::NEG_INFINITY;
        let mut max_sy = f32::NEG_INFINITY;
        let mut any_in_front = false;
        let mut any_behind = false;

        for pt in &sample_pts {
            let vpt = view.transform_point3(*pt);
            // RH camera looks along -Z: view_z <= -near means in front of near plane
            if vpt.z > -scene.camera.near {
                any_behind = true;
            }
            if vpt.z < -1e-4 {
                any_in_front = true;
                let clip: Vec4 = view_proj * Vec4::new(pt.x, pt.y, pt.z, 1.0);
                if clip.w > 1e-4 {
                    let ndc_x = clip.x / clip.w;
                    let ndc_y = clip.y / clip.w;
                    let sx = 0.5 * (ndc_x + 1.0);
                    let sy = 0.5 * (1.0 - ndc_y);
                    min_sx = min_sx.min(sx);
                    min_sy = min_sy.min(sy);
                    max_sx = max_sx.max(sx);
                    max_sy = max_sy.max(sy);
                }
            }
        }

        let overlaps_screen = any_in_front
            && min_sx.is_finite()
            && max_sx > 0.0
            && min_sx < 1.0
            && max_sy > 0.0
            && min_sy < 1.0;

        let mut clipped_edges = Vec::new();
        let (screen_bbox, clipped_area_pct) = if overlaps_screen {
            if min_sx < 0.0 {
                clipped_edges.push("left".to_string());
            }
            if max_sx > 1.0 {
                clipped_edges.push("right".to_string());
            }
            if min_sy < 0.0 {
                clipped_edges.push("top".to_string());
            }
            if max_sy > 1.0 {
                clipped_edges.push("bottom".to_string());
            }
            if any_behind {
                clipped_edges.push("near".to_string());
            }
            let total_area = ((max_sx - min_sx) * (max_sy - min_sy)).max(1e-8);
            let ix0 = min_sx.clamp(0.0, 1.0);
            let iy0 = min_sy.clamp(0.0, 1.0);
            let ix1 = max_sx.clamp(0.0, 1.0);
            let iy1 = max_sy.clamp(0.0, 1.0);
            let inside_area = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
            let clip_pct = ((1.0 - inside_area / total_area).clamp(0.0, 1.0)) * 100.0;
            (Some([ix0, iy0, ix1, iy1]), clip_pct)
        } else {
            (None, 0.0)
        };

        let vis_rays = accum.visible_rays[idx];
        let mut pot_rays = accum.potential_rays[idx];
        let mut occluders_map: BTreeMap<usize, u32> = BTreeMap::new();
        for occ_idx in 0..n_obj {
            let cnt = accum.occluder_hits[idx * n_obj + occ_idx];
            if cnt > 0 {
                occluders_map.insert(occ_idx, cnt);
            }
        }

        // Centroid fallback ray for tiny objects inside frustum that fell between grid samples
        let mut effective_vis_rays = vis_rays;
        if overlaps_screen && pot_rays == 0 {
            let cdir = (center - cam_pos).normalize_or_zero();
            if cdir.length_squared() > 1e-6 {
                let chits = bvh.trace_all_objects(
                    cam_pos.to_array(),
                    cdir.to_array(),
                    scene.camera.near,
                    scene.camera.far,
                );
                if let Some(&(first_obj, _)) = chits.first() {
                    if first_obj as usize == idx {
                        effective_vis_rays = 1;
                        pot_rays = 1;
                    } else if chits.iter().any(|&(o, _)| o as usize == idx) {
                        pot_rays = 1;
                        *occluders_map.entry(first_obj as usize).or_insert(0) += 1;
                    }
                }
            }
        }

        let frame_coverage_pct = (vis_rays as f32 / total_rays) * 100.0;
        let visibility_pct = if !overlaps_screen {
            0.0
        } else if pot_rays > 0 {
            (effective_vis_rays as f32 / pot_rays as f32) * 100.0
        } else {
            100.0
        };

        let mut occluders: Vec<OccluderInfo> = if pot_rays > 0 {
            occluders_map
                .into_iter()
                .map(|(occ_idx, cnt)| OccluderInfo {
                    id: objects[occ_idx].id.clone(),
                    occluded_pct: (cnt as f32 / pot_rays as f32) * 100.0,
                })
                .collect()
        } else {
            Vec::new()
        };
        occluders.sort_by(|a, b| b.occluded_pct.total_cmp(&a.occluded_pct));

        if !obj.is_static_support {
            if !overlaps_screen {
                warnings.push(FramingWarning {
                    code: "OUT_OF_FRAME".into(),
                    severity: "warning".into(),
                    object_id: obj.id.clone(),
                    message: format!("'{}' is completely outside the camera frustum", obj.id),
                });
            } else {
                if !clipped_edges.is_empty() && clipped_area_pct > 1.0 {
                    warnings.push(FramingWarning {
                        code: "EDGE_CLIPPED".into(),
                        severity: "warning".into(),
                        object_id: obj.id.clone(),
                        message: format!(
                            "'{}' is clipped on edge(s) {:?} ({:.1}% of projected bbox)",
                            obj.id, clipped_edges, clipped_area_pct
                        ),
                    });
                }
                if pot_rays > 0 && vis_rays == 0 && !occluders.is_empty() {
                    warnings.push(FramingWarning {
                        code: "FULLY_OCCLUDED".into(),
                        severity: "error".into(),
                        object_id: obj.id.clone(),
                        message: format!(
                            "'{}' is 100% occluded from camera by {:?}",
                            obj.id,
                            occluders.iter().map(|o| o.id.as_str()).collect::<Vec<_>>()
                        ),
                    });
                } else if visibility_pct < 50.0 && !occluders.is_empty() {
                    warnings.push(FramingWarning {
                        code: "HEAVILY_OCCLUDED".into(),
                        severity: "warning".into(),
                        object_id: obj.id.clone(),
                        message: format!(
                            "'{}' visibility is only {:.1}% (occluded by {:?})",
                            obj.id,
                            visibility_pct,
                            occluders.iter().map(|o| o.id.as_str()).collect::<Vec<_>>()
                        ),
                    });
                }
            }
            if facing_deg > 110.0 {
                warnings.push(FramingWarning {
                    code: "FACING_AWAY".into(),
                    severity: "info".into(),
                    object_id: obj.id.clone(),
                    message: format!(
                        "'{}' forward axis faces away from camera ({:.1} deg)",
                        obj.id, facing_deg
                    ),
                });
            }
        }

        summaries.push(ObjectFramingSummary {
            id: obj.id.clone(),
            in_frustum: overlaps_screen,
            screen_bbox,
            clipped_edges,
            clipped_area_pct,
            frame_coverage_pct,
            visibility_pct,
            occluders,
            facing_camera_deg: facing_deg,
            distance_to_camera_m: dist_m,
        });
    }

    FramingReport {
        timing_ms: t0.elapsed().as_secs_f64() * 1000.0,
        resolution: [scene.width, scene.height],
        ray_grid: [gw, gh],
        objects: summaries,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_geom::{build_world_bvh, resolve_scene_objects};
    use prismx_ir::{CameraSpec, GeometrySpec, SceneObject, TransformSpec};

    fn make_box(id: &str, size: [f32; 3], pos: [f32; 3]) -> SceneObject {
        SceneObject {
            id: id.into(),
            geometry: GeometrySpec::Box { size },
            material: None,
            transform: TransformSpec {
                position: pos,
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        }
    }

    #[test]
    fn detects_occlusion_out_of_frame_and_right_edge_clipping() {
        let mut scene = SceneDocument {
            width: 1280,
            height: 720,
            camera: CameraSpec {
                position: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                fov_y_deg: 45.0,
                ..Default::default()
            },
            ..Default::default()
        };
        // Hero sphere at origin, occluded by a wall between z=0 and z=5
        scene.objects.push(SceneObject {
            id: "hero".into(),
            geometry: GeometrySpec::Sphere {
                radius: 0.6,
                segments: 24,
                rings: 12,
            },
            material: None,
            transform: TransformSpec::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        scene.objects.push(make_box("wall", [2.5, 2.5, 0.2], [0.0, 0.0, 2.0]));
        // Object behind camera
        scene.objects.push(make_box("behind_cam", [1.0, 1.0, 1.0], [0.0, 0.0, 9.0]));
        // Object half off right edge at z=0: half-width of view at d=5 with fov=45, aspect=16/9 is 5*tan(22.5)*16/9 ~= 3.68m
        scene.objects.push(make_box("right_clip", [1.4, 1.0, 1.0], [3.7, 0.0, 0.0]));

        let resolved = resolve_scene_objects(&scene, None).unwrap();
        let bvh = build_world_bvh(&resolved, &BTreeMap::new());
        let rep = inspect_framing(&scene, &resolved, &bvh, 160, 90);

        let hero = rep.objects.iter().find(|o| o.id == "hero").unwrap();
        assert!(hero.visibility_pct < 20.0, "expected hero occluded <20%, got {}", hero.visibility_pct);
        assert!(
            hero.occluders.iter().any(|o| o.id == "wall"),
            "expected 'wall' in hero occluders, got {:?}",
            hero.occluders
        );

        let behind = rep.objects.iter().find(|o| o.id == "behind_cam").unwrap();
        assert!(!behind.in_frustum);
        assert!(rep.warnings.iter().any(|w| w.object_id == "behind_cam" && w.code == "OUT_OF_FRAME"));

        let right_obj = rep.objects.iter().find(|o| o.id == "right_clip").unwrap();
        assert!(right_obj.in_frustum);
        assert!(
            right_obj.clipped_edges.iter().any(|e| e == "right"),
            "expected 'right' clipped edge, got {:?}",
            right_obj.clipped_edges
        );
        assert!(rep.warnings.iter().any(|w| w.object_id == "right_clip" && w.code == "EDGE_CLIPPED"));
    }
}
