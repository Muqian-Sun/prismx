use crate::PhysicsError;
use prismx_geom::ResolvedObject;
use prismx_ir::{AlignAnchor, AlignAxis, SceneDocument, SpatialConstraintSpec};
use std::collections::HashMap;

fn anchor_value(min: f32, max: f32, anchor: AlignAnchor) -> f32 {
    match anchor {
        AlignAnchor::Min => min,
        AlignAnchor::Center => 0.5 * (min + max),
        AlignAnchor::Max => max,
    }
}

pub fn solve_scene_constraints(
    scene: &SceneDocument,
    objects: &mut [ResolvedObject],
) -> Result<(), PhysicsError> {
    let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(objects.len());
    for (idx, obj) in objects.iter().enumerate() {
        id_to_idx.insert(obj.id.clone(), idx);
    }

    for constraint in &scene.constraints {
        match constraint {
            SpatialConstraintSpec::PlaceOn {
                object_id,
                target_id,
                offset_y,
                align_xz,
            } => {
                let obj_idx = *id_to_idx
                    .get(object_id)
                    .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown object '{object_id}'")))?;
                let tgt_idx = *id_to_idx
                    .get(target_id)
                    .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown target '{target_id}'")))?;
                if obj_idx == tgt_idx {
                    return Err(PhysicsError::ConstraintError(format!(
                        "object '{object_id}' cannot be placed on itself"
                    )));
                }

                let tgt_aabb = objects[tgt_idx].world_aabb;
                let obj_aabb = objects[obj_idx].world_aabb;
                let dy = (tgt_aabb.max[1] + offset_y) - obj_aabb.min[1];
                objects[obj_idx].transform.position[1] += dy;

                if *align_xz {
                    let obj_center = obj_aabb.center();
                    let tgt_center = tgt_aabb.center();
                    objects[obj_idx].transform.position[0] += tgt_center[0] - obj_center[0];
                    objects[obj_idx].transform.position[2] += tgt_center[2] - obj_center[2];
                }
                objects[obj_idx].recompute_world_bounds();
            }
            SpatialConstraintSpec::AlignTo {
                object_id,
                target_id,
                axis,
                anchor,
            } => {
                let obj_idx = *id_to_idx
                    .get(object_id)
                    .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown object '{object_id}'")))?;
                let tgt_idx = *id_to_idx
                    .get(target_id)
                    .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown target '{target_id}'")))?;
                if obj_idx == tgt_idx {
                    return Err(PhysicsError::ConstraintError(format!(
                        "object '{object_id}' cannot align to itself"
                    )));
                }

                let axis_idx = match axis {
                    AlignAxis::X => 0,
                    AlignAxis::Y => 1,
                    AlignAxis::Z => 2,
                };
                let obj_aabb = objects[obj_idx].world_aabb;
                let tgt_aabb = objects[tgt_idx].world_aabb;
                let v_obj = anchor_value(obj_aabb.min[axis_idx], obj_aabb.max[axis_idx], *anchor);
                let v_tgt = anchor_value(tgt_aabb.min[axis_idx], tgt_aabb.max[axis_idx], *anchor);
                objects[obj_idx].transform.position[axis_idx] += v_tgt - v_obj;
                objects[obj_idx].recompute_world_bounds();
            }
            SpatialConstraintSpec::FaceToward {
                object_id,
                target_id,
                point,
            } => {
                let obj_idx = *id_to_idx
                    .get(object_id)
                    .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown object '{object_id}'")))?;
                let target_pt = if let Some(tid) = target_id {
                    let tgt_idx = *id_to_idx
                        .get(tid)
                        .ok_or_else(|| PhysicsError::ConstraintError(format!("unknown target '{tid}'")))?;
                    objects[tgt_idx].world_aabb.center()
                } else if let Some(pt) = point {
                    *pt
                } else {
                    return Err(PhysicsError::ConstraintError(
                        "face_toward requires target_id or point".into(),
                    ));
                };

                let origin = objects[obj_idx].world_aabb.center();
                let dx = target_pt[0] - origin[0];
                let dz = target_pt[2] - origin[2];
                if dx * dx + dz * dz > 1e-8 {
                    let fwd = objects[obj_idx].forward_axis;
                    let base_yaw = fwd[0].atan2(fwd[2]);
                    let desired_yaw = dx.atan2(dz);
                    let delta_deg = (desired_yaw - base_yaw).to_degrees();
                    objects[obj_idx].transform.rotation_deg[1] = delta_deg;
                    objects[obj_idx].recompute_world_bounds();
                }
            }
        }
    }

    Ok(())
}
