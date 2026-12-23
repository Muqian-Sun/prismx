use prismx_geom::{Aabb3, ResolvedObject};
use prismx_ir::SceneDocument;
use prismx_physics::{analyze_supports, detect_collisions, CollisionContact, SupportStatus};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObjectSpatialSummary {
    pub id: String,
    pub visible: bool,
    pub is_static_support: bool,
    pub world_aabb_min: [f32; 3],
    pub world_aabb_max: [f32; 3],
    pub size_m: [f32; 3],
    pub center_m: [f32; 3],
    pub volume_m3: f32,
    pub triangle_count: usize,
    pub support_id: Option<String>,
    pub vertical_gap_mm: Option<f32>,
    pub support_status: SupportStatus,
    pub com_over_support: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialRelation {
    pub subject_id: String,
    pub target_id: String,
    pub relation: String,
    pub center_distance_m: f32,
    pub surface_distance_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialWarning {
    pub code: String,
    pub severity: String,
    pub object_ids: Vec<String>,
    pub message: String,
    pub suggested_delta_y_m: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialReport {
    pub timing_ms: f64,
    pub object_count: usize,
    pub objects: Vec<ObjectSpatialSummary>,
    pub collisions: Vec<CollisionContact>,
    pub relations: Vec<SpatialRelation>,
    pub warnings: Vec<SpatialWarning>,
}

fn aabb_surface_distance(a: &Aabb3, b: &Aabb3) -> f32 {
    let mut sq = 0.0f32;
    for k in 0..3 {
        if a.max[k] < b.min[k] {
            let d = b.min[k] - a.max[k];
            sq += d * d;
        } else if b.max[k] < a.min[k] {
            let d = a.min[k] - b.max[k];
            sq += d * d;
        }
    }
    sq.sqrt()
}

fn aabb_contains(outer: &Aabb3, inner: &Aabb3) -> bool {
    (0..3).all(|k| inner.min[k] >= outer.min[k] - 1e-4 && inner.max[k] <= outer.max[k] + 1e-4)
}

pub fn inspect_spatial(_scene: &SceneDocument, objects: &[ResolvedObject]) -> SpatialReport {
    let t0 = Instant::now();
    let collisions = detect_collisions(objects);
    let supports = analyze_supports(objects);

    let mut summaries = Vec::with_capacity(objects.len());
    let mut warnings = Vec::new();
    let mut relations = Vec::new();

    for (obj, sup) in objects.iter().zip(supports.iter()) {
        let aabb = &obj.world_aabb;
        let size = aabb.size();
        let center = aabb.center();
        summaries.push(ObjectSpatialSummary {
            id: obj.id.clone(),
            visible: obj.visible,
            is_static_support: obj.is_static_support,
            world_aabb_min: aabb.min,
            world_aabb_max: aabb.max,
            size_m: size,
            center_m: center,
            volume_m3: aabb.volume(),
            triangle_count: obj.local_mesh.indices.len(),
            support_id: sup.support_id.clone(),
            vertical_gap_mm: sup.vertical_gap_mm,
            support_status: sup.support_status,
            com_over_support: sup.com_over_support,
        });

        if obj.visible && !obj.is_static_support {
            match sup.support_status {
                SupportStatus::Floating => {
                    let gap_mm = sup.vertical_gap_mm.unwrap_or(0.0);
                    warnings.push(SpatialWarning {
                        code: "FLOATING_OBJECT".into(),
                        severity: "warning".into(),
                        object_ids: match &sup.support_id {
                            Some(sid) => vec![obj.id.clone(), sid.clone()],
                            None => vec![obj.id.clone()],
                        },
                        message: format!(
                            "'{}' is floating {:.2} mm above '{}'",
                            obj.id,
                            gap_mm,
                            sup.support_id.as_deref().unwrap_or("unknown")
                        ),
                        suggested_delta_y_m: Some(-gap_mm / 1000.0),
                    });
                }
                SupportStatus::Sunken => {
                    let gap_mm = sup.vertical_gap_mm.unwrap_or(0.0);
                    warnings.push(SpatialWarning {
                        code: "SUNKEN_OBJECT".into(),
                        severity: "warning".into(),
                        object_ids: match &sup.support_id {
                            Some(sid) => vec![obj.id.clone(), sid.clone()],
                            None => vec![obj.id.clone()],
                        },
                        message: format!(
                            "'{}' is sunken {:.2} mm into '{}'",
                            obj.id,
                            -gap_mm,
                            sup.support_id.as_deref().unwrap_or("unknown")
                        ),
                        suggested_delta_y_m: Some(-gap_mm / 1000.0),
                    });
                }
                SupportStatus::Resting => {
                    if let Some(sid) = &sup.support_id {
                        let sup_obj = objects.iter().find(|o| o.id == *sid);
                        let (cd, sd) = if let Some(so) = sup_obj {
                            let c1 = obj.world_aabb.center();
                            let c2 = so.world_aabb.center();
                            let cd = ((c1[0] - c2[0]).powi(2)
                                + (c1[1] - c2[1]).powi(2)
                                + (c1[2] - c2[2]).powi(2))
                            .sqrt();
                            (cd, 0.0)
                        } else {
                            (0.0, 0.0)
                        };
                        relations.push(SpatialRelation {
                            subject_id: obj.id.clone(),
                            target_id: sid.clone(),
                            relation: "on_top_of".into(),
                            center_distance_m: cd,
                            surface_distance_m: sd,
                        });
                    }
                }
                SupportStatus::Static | SupportStatus::Unsupported => {}
            }

            if sup.com_over_support == Some(false) {
                warnings.push(SpatialWarning {
                    code: "UNSTABLE_SUPPORT".into(),
                    severity: "warning".into(),
                    object_ids: match &sup.support_id {
                        Some(sid) => vec![obj.id.clone(), sid.clone()],
                        None => vec![obj.id.clone()],
                    },
                    message: format!(
                        "Center of mass of '{}' overhangs support '{}'",
                        obj.id,
                        sup.support_id.as_deref().unwrap_or("unknown")
                    ),
                    suggested_delta_y_m: None,
                });
            }

            let max_dim = size[0].max(size[1]).max(size[2]);
            let min_pos_dim = size
                .into_iter()
                .filter(|&d| d > 0.0)
                .fold(f32::INFINITY, f32::min);
            if max_dim > 1000.0 || (min_pos_dim.is_finite() && min_pos_dim < 1e-3) {
                warnings.push(SpatialWarning {
                    code: "EXTREME_SCALE".into(),
                    severity: "info".into(),
                    object_ids: vec![obj.id.clone()],
                    message: format!("'{}' has extreme physical dimensions {size:?} m", obj.id),
                    suggested_delta_y_m: None,
                });
            }
        }
    }

    for col in &collisions {
        warnings.push(SpatialWarning {
            code: "PENETRATION".into(),
            severity: "error".into(),
            object_ids: vec![col.object_a.clone(), col.object_b.clone()],
            message: format!(
                "'{}' and '{}' penetrate by {:.2} mm",
                col.object_a, col.object_b, col.penetration_depth_mm
            ),
            suggested_delta_y_m: None,
        });
    }

    // Pairwise spatial relations for non-static objects (bounded cleanly)
    for i in 0..objects.len() {
        if !objects[i].visible {
            continue;
        }
        for j in (i + 1)..objects.len() {
            if !objects[j].visible {
                continue;
            }
            if objects[i].is_static_support && objects[j].is_static_support {
                continue;
            }
            let a = &objects[i].world_aabb;
            let b = &objects[j].world_aabb;
            let ca = a.center();
            let cb = b.center();
            let center_dist =
                ((ca[0] - cb[0]).powi(2) + (ca[1] - cb[1]).powi(2) + (ca[2] - cb[2]).powi(2))
                    .sqrt();
            let surf_dist = aabb_surface_distance(a, b);
            let rel = if aabb_contains(b, a) {
                "inside"
            } else if aabb_contains(a, b) {
                "contains"
            } else {
                let dx = ca[0] - cb[0];
                let dy = ca[1] - cb[1];
                let dz = ca[2] - cb[2];
                if dy.abs() >= dx.abs() && dy.abs() >= dz.abs() {
                    if dy >= 0.0 {
                        "above"
                    } else {
                        "below"
                    }
                } else if dx.abs() >= dz.abs() {
                    if dx >= 0.0 {
                        "right_of"
                    } else {
                        "left_of"
                    }
                } else if dz >= 0.0 {
                    "in_front_of"
                } else {
                    "behind"
                }
            };
            relations.push(SpatialRelation {
                subject_id: objects[i].id.clone(),
                target_id: objects[j].id.clone(),
                relation: rel.into(),
                center_distance_m: center_dist,
                surface_distance_m: surf_dist,
            });
        }
    }

    SpatialReport {
        timing_ms: t0.elapsed().as_secs_f64() * 1000.0,
        object_count: objects.len(),
        objects: summaries,
        collisions,
        relations,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_geom::resolve_scene_objects;
    use prismx_ir::{GeometrySpec, SceneObject, SpatialConstraintSpec, TransformSpec};
    use prismx_physics::solve_scene_constraints;

    #[test]
    fn spatial_report_gives_actionable_remediation_and_clears_after_fix() {
        let mut scene = SceneDocument::default();
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane {
                width: 10.0,
                depth: 10.0,
            },
            material: None,
            transform: TransformSpec::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: true,
        });
        scene.objects.push(SceneObject {
            id: "cube".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            material: None,
            transform: TransformSpec {
                position: [0.0, 0.52, 0.0], // floating 20mm
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });

        let resolved = resolve_scene_objects(&scene, None).unwrap();
        let rep = inspect_spatial(&scene, &resolved);
        let warn = rep
            .warnings
            .iter()
            .find(|w| w.code == "FLOATING_OBJECT")
            .expect("expected FLOATING_OBJECT warning");
        let dy = warn.suggested_delta_y_m.unwrap();
        assert!((dy + 0.02).abs() < 0.001, "expected -0.02m suggestion, got {dy}");

        scene.constraints.push(SpatialConstraintSpec::PlaceOn {
            object_id: "cube".into(),
            target_id: "floor".into(),
            offset_y: 0.0,
            align_xz: false,
        });
        let mut resolved2 = resolve_scene_objects(&scene, None).unwrap();
        solve_scene_constraints(&scene, &mut resolved2).unwrap();
        let rep2 = inspect_spatial(&scene, &resolved2);
        assert!(
            rep2.warnings.is_empty(),
            "expected 0 warnings after place_on, got {:?}",
            rep2.warnings
        );
    }
}
