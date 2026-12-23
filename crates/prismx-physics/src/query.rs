use crate::shapes::{build_physics_shape, PhysicsShapeEntry};
use prismx_geom::{Aabb3, ResolvedObject};
use serde::{Deserialize, Serialize};

const PENETRATION_THRESHOLD_M: f32 = 1e-4; // 0.1 mm

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionContact {
    pub object_a: String,
    pub object_b: String,
    pub penetration_depth_mm: f32,
    pub contact_point: [f32; 3],
    pub contact_normal: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportStatus {
    Static,
    Resting,
    Floating,
    Sunken,
    Unsupported,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupportAnalysis {
    pub object_id: String,
    pub support_id: Option<String>,
    pub vertical_gap_mm: Option<f32>,
    pub support_status: SupportStatus,
    pub com_over_support: Option<bool>,
}

fn aabb_overlaps(a: &Aabb3, b: &Aabb3, pad: f32) -> bool {
    a.min[0] <= b.max[0] + pad
        && a.max[0] >= b.min[0] - pad
        && a.min[1] <= b.max[1] + pad
        && a.max[1] >= b.min[1] - pad
        && a.min[2] <= b.max[2] + pad
        && a.max[2] >= b.min[2] - pad
}

fn xz_overlap_area(a: &Aabb3, b: &Aabb3) -> f32 {
    let ox = (a.max[0].min(b.max[0]) - a.min[0].max(b.min[0])).max(0.0);
    let oz = (a.max[2].min(b.max[2]) - a.min[2].max(b.min[2])).max(0.0);
    ox * oz
}

fn query_contact_pair(a: &PhysicsShapeEntry, b: &PhysicsShapeEntry) -> Option<parry3d::query::Contact> {
    if let Ok(Some(c)) = parry3d::query::contact(&a.pose, a.shape.as_ref(), &b.pose, b.shape.as_ref(), 0.0) {
        if c.dist < -PENETRATION_THRESHOLD_M {
            return Some(c);
        }
    }
    // Fallback for nested TriMesh vs TriMesh (or TriMesh vs solid) using convex hull surrogate
    if a.convex_fallback.is_some() || b.convex_fallback.is_some() {
        let sa = a.convex_fallback.as_ref().unwrap_or(&a.shape);
        let sb = b.convex_fallback.as_ref().unwrap_or(&b.shape);
        if let Ok(Some(c)) = parry3d::query::contact(&a.pose, sa.as_ref(), &b.pose, sb.as_ref(), 0.0) {
            if c.dist < -PENETRATION_THRESHOLD_M {
                return Some(c);
            }
        }
    }
    None
}

pub fn detect_collisions(objects: &[ResolvedObject]) -> Vec<CollisionContact> {
    let entries: Vec<PhysicsShapeEntry> = objects.iter().map(build_physics_shape).collect();
    let mut contacts = Vec::new();

    for i in 0..objects.len() {
        if !objects[i].visible {
            continue;
        }
        for j in (i + 1)..objects.len() {
            if !objects[j].visible {
                continue;
            }
            if !aabb_overlaps(&objects[i].world_aabb, &objects[j].world_aabb, 1e-4) {
                continue;
            }
            if let Some(c) = query_contact_pair(&entries[i], &entries[j]) {
                let mid = (c.point1 + c.point2) * 0.5;
                contacts.push(CollisionContact {
                    object_a: objects[i].id.clone(),
                    object_b: objects[j].id.clone(),
                    penetration_depth_mm: (-c.dist) * 1000.0,
                    contact_point: [mid.x, mid.y, mid.z],
                    contact_normal: [c.normal1.x, c.normal1.y, c.normal1.z],
                });
            }
        }
    }

    contacts
}

pub fn analyze_supports(objects: &[ResolvedObject]) -> Vec<SupportAnalysis> {
    let entries: Vec<PhysicsShapeEntry> = objects.iter().map(build_physics_shape).collect();
    let mut out = Vec::with_capacity(objects.len());

    for (i, obj) in objects.iter().enumerate() {
        if !obj.visible {
            out.push(SupportAnalysis {
                object_id: obj.id.clone(),
                support_id: None,
                vertical_gap_mm: None,
                support_status: SupportStatus::Unsupported,
                com_over_support: None,
            });
            continue;
        }
        if obj.is_static_support {
            out.push(SupportAnalysis {
                object_id: obj.id.clone(),
                support_id: None,
                vertical_gap_mm: Some(0.0),
                support_status: SupportStatus::Static,
                com_over_support: Some(true),
            });
            continue;
        }

        let com = obj.world_aabb.center();
        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::INFINITY;
        let mut best_gap_m = 0.0f32;

        for (j, cand) in objects.iter().enumerate() {
            if i == j || !cand.visible {
                continue;
            }
            // Candidate must overlap horizontally in XZ and not be an upper object floating entirely above us.
            if xz_overlap_area(&obj.world_aabb, &cand.world_aabb) <= 1e-8 {
                continue;
            }
            if cand.world_aabb.max[1] > obj.world_aabb.max[1] + 1e-3 && !cand.is_static_support {
                continue;
            }
            // Vertical signed gap between object bottom and candidate top
            let raw_gap_m = obj.world_aabb.min[1] - cand.world_aabb.max[1];
            // Refine using exact shape distance / penetration if near vertical surface
            let gap_m = if raw_gap_m >= -1e-4 {
                if let Ok(d) = parry3d::query::distance(
                    &entries[i].pose,
                    entries[i].shape.as_ref(),
                    &entries[j].pose,
                    entries[j].shape.as_ref(),
                ) {
                    if d.distance > raw_gap_m.abs() {
                        raw_gap_m
                    } else {
                        d.distance
                    }
                } else {
                    raw_gap_m
                }
            } else if let Some(c) = query_contact_pair(&entries[i], &entries[j]) {
                c.dist.min(raw_gap_m)
            } else {
                raw_gap_m
            };

            let score = gap_m.abs();
            // Prefer closer vertical surface; break ties in favor of static support or larger XZ overlap
            let is_better = if (score - best_score).abs() < 1e-4 {
                cand.is_static_support && !best_idx.is_some_and(|b| objects[b].is_static_support)
            } else {
                score < best_score
            };
            if is_better {
                best_score = score;
                best_idx = Some(j);
                best_gap_m = gap_m;
            }
        }

        if let Some(sup_idx) = best_idx {
            let sup = &objects[sup_idx];
            let gap_mm = best_gap_m * 1000.0;
            let status = if gap_mm.abs() <= 1.0 {
                SupportStatus::Resting
            } else if gap_mm > 1.0 {
                SupportStatus::Floating
            } else {
                SupportStatus::Sunken
            };
            let com_ok = com[0] >= sup.world_aabb.min[0] - 1e-4
                && com[0] <= sup.world_aabb.max[0] + 1e-4
                && com[2] >= sup.world_aabb.min[2] - 1e-4
                && com[2] <= sup.world_aabb.max[2] + 1e-4;
            out.push(SupportAnalysis {
                object_id: obj.id.clone(),
                support_id: Some(sup.id.clone()),
                vertical_gap_mm: Some(gap_mm),
                support_status: status,
                com_over_support: Some(com_ok),
            });
        } else {
            out.push(SupportAnalysis {
                object_id: obj.id.clone(),
                support_id: None,
                vertical_gap_mm: None,
                support_status: SupportStatus::Unsupported,
                com_over_support: None,
            });
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::solve_scene_constraints;
    use prismx_geom::resolve_scene_objects;
    use prismx_ir::{GeometrySpec, SceneDocument, SceneObject, SpatialConstraintSpec, TransformSpec};

    fn make_box(id: &str, size: [f32; 3], pos: [f32; 3], static_sup: bool) -> SceneObject {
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
            is_static_support: static_sup,
        }
    }

    fn write_test_glb_box(path: &std::path::Path, half: f32) {
        // Minimal valid single-cube GLB in binary glTF 2.0 format
        let p: Vec<[f32; 3]> = vec![
            [-half, -half, half], [half, -half, half], [half, half, half], [-half, half, half],
            [half, -half, -half], [-half, -half, -half], [-half, half, -half], [half, half, -half],
        ];
        let idx: Vec<u16> = vec![
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            1, 4, 7, 1, 7, 2,
            5, 0, 3, 5, 3, 6,
            3, 2, 7, 3, 7, 6,
            5, 4, 1, 5, 1, 0,
        ];
        let mut bin = Vec::new();
        for v in &p {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let idx_offset = bin.len();
        for i in &idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0, "name": "CubeMesh" }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": p.len() * 12, "target": 34962 },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx.len() * 2, "target": 34963 }
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": p.len(),
                    "type": "VEC3",
                    "min": [-half, -half, -half],
                    "max": [half, half, half]
                },
                {
                    "bufferView": 1,
                    "componentType": 5123,
                    "count": idx.len(),
                    "type": "SCALAR"
                }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // JSON
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes()); // BIN
        glb.extend_from_slice(&bin);
        std::fs::write(path, glb).unwrap();
    }

    #[test]
    fn detects_5mm_penetration_and_20mm_floating_and_place_on_fixes_it() {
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
        // Base cube height 1.0 centered at y=0.5 -> spans y=[0.0, 1.0]
        scene.objects.push(make_box("base", [1.0, 1.0, 1.0], [0.0, 0.5, 0.0], false));
        // Floating cube 20mm above base top: center at y=1.52 -> bottom at 1.02
        scene.objects.push(make_box("floater", [0.4, 1.0, 0.4], [0.0, 1.52, 0.0], false));
        // Sunken cube penetrating base by 5mm on the side (x=0.995 -> overlap 5mm)
        scene.objects.push(make_box("collider", [1.0, 1.0, 1.0], [0.995, 0.5, 0.0], false));

        let resolved = resolve_scene_objects(&scene, None).unwrap();
        let collisions = detect_collisions(&resolved);
        let pen = collisions
            .iter()
            .find(|c| {
                (c.object_a == "base" && c.object_b == "collider")
                    || (c.object_b == "base" && c.object_a == "collider")
            })
            .expect("expected collision between base and collider");
        assert!(
            (4.5..=5.5).contains(&pen.penetration_depth_mm),
            "expected ~5.0mm penetration, got {}",
            pen.penetration_depth_mm
        );

        let supports = analyze_supports(&resolved);
        let fl = supports.iter().find(|s| s.object_id == "floater").unwrap();
        assert_eq!(fl.support_status, SupportStatus::Floating);
        assert_eq!(fl.support_id.as_deref(), Some("base"));
        let gap = fl.vertical_gap_mm.unwrap();
        assert!((19.5..=20.5).contains(&gap), "expected ~20mm gap, got {gap}");

        // Now solve place_on(floater, base) and move collider away -> zero warnings!
        scene.objects.retain(|o| o.id != "collider");
        scene.constraints.push(SpatialConstraintSpec::PlaceOn {
            object_id: "floater".into(),
            target_id: "base".into(),
            offset_y: 0.0,
            align_xz: true,
        });
        let mut resolved2 = resolve_scene_objects(&scene, None).unwrap();
        solve_scene_constraints(&scene, &mut resolved2).unwrap();
        assert!(detect_collisions(&resolved2).is_empty());
        let sup2 = analyze_supports(&resolved2);
        let fl2 = sup2.iter().find(|s| s.object_id == "floater").unwrap();
        assert_eq!(fl2.support_status, SupportStatus::Resting);
        assert!(fl2.vertical_gap_mm.unwrap().abs() < 0.1);
    }

    #[test]
    fn detects_penetration_between_overlapping_glb_trimeshes() {
        let dir = tempfile::tempdir().unwrap();
        let glb_path = dir.path().join("cube.glb");
        write_test_glb_box(&glb_path, 0.5);

        let mut scene = SceneDocument::default();
        scene.objects.push(SceneObject {
            id: "glb_a".into(),
            geometry: GeometrySpec::Gltf {
                path: glb_path.to_string_lossy().into_owned(),
                node: None,
                up_axis: Default::default(),
            },
            material: None,
            transform: TransformSpec {
                position: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        scene.objects.push(SceneObject {
            id: "glb_b".into(),
            geometry: GeometrySpec::Gltf {
                path: glb_path.to_string_lossy().into_owned(),
                node: None,
                up_axis: Default::default(),
            },
            material: None,
            transform: TransformSpec {
                position: [0.995, 0.5, 0.0], // 5mm X overlap between 1m cubes
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });

        let resolved = resolve_scene_objects(&scene, None).unwrap();
        let collisions = detect_collisions(&resolved);
        assert_eq!(collisions.len(), 1, "expected 1 GLB trimesh collision, got {collisions:?}");
        assert!(
            (4.5..=5.5).contains(&collisions[0].penetration_depth_mm),
            "got {}mm",
            collisions[0].penetration_depth_mm
        );
    }
}
