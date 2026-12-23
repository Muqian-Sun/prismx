use crate::shapes::build_physics_shape;
use crate::PhysicsError;
use prismx_geom::ResolvedObject;
use prismx_ir::{
    AnimationTrackSpec, EasingSpec, Keyframe, RigidBodySpec, RigidBodyType, SceneDocument,
};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettledObjectPose {
    pub id: String,
    pub position: [f32; 3],
    pub rotation_deg: [f32; 3],
    pub settled: bool,
    pub linear_speed: f32,
    pub angular_speed: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettleReport {
    pub timing_ms: f64,
    pub steps_simulated: u32,
    pub settled_all: bool,
    pub objects: Vec<SettledObjectPose>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakePhysicsReport {
    pub timing_ms: f64,
    pub fps: f32,
    pub frame_count: u32,
    pub tracks: Vec<AnimationTrackSpec>,
}

fn pose_to_pos_rot_deg(pose: &Pose) -> ([f32; 3], [f32; 3]) {
    let p = [pose.translation.x, pose.translation.y, pose.translation.z];
    let q_arr = pose.rotation.to_array();
    let q = glam::Quat::from_xyzw(q_arr[0], q_arr[1], q_arr[2], q_arr[3]).normalize();
    let (rz, ry, rx) = q.to_euler(glam::EulerRot::ZYX);
    (p, [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()])
}

struct SimWorld {
    pipeline: PhysicsPipeline,
    gravity: Vector,
    params: IntegrationParameters,
    islands: IslandManager,
    broad_phase: BroadPhaseBvh,
    narrow_phase: NarrowPhase,
    bodies: RigidBodySet,
    colliders: ColliderSet,
    impulse_joints: ImpulseJointSet,
    multibody_joints: MultibodyJointSet,
    soft_bodies: SoftBodySet,
    ccd_solver: CCDSolver,
    dynamic_entries: Vec<(usize, RigidBodyHandle)>,
}

impl SimWorld {
    fn from_scene(
        scene: &SceneDocument,
        objects: &[ResolvedObject],
        dt: f32,
        gravity: [f32; 3],
    ) -> Result<Self, PhysicsError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(PhysicsError::ConstraintError("physics dt must be finite and > 0".into()));
        }
        if !gravity.iter().all(|v| v.is_finite()) {
            return Err(PhysicsError::ConstraintError("gravity vector must be finite".into()));
        }

        let mut spec_by_id: HashMap<&str, &prismx_ir::SceneObject> =
            HashMap::with_capacity(scene.objects.len());
        for so in &scene.objects {
            spec_by_id.insert(so.id.as_str(), so);
        }

        let mut bodies = RigidBodySet::new();
        let mut colliders = ColliderSet::new();
        let mut dynamic_entries = Vec::new();

        for (slot, obj) in objects.iter().enumerate() {
            if !obj.visible {
                continue;
            }
            let base_id = obj.instance_group_id.as_deref().unwrap_or(obj.id.as_str());
            let rb_spec: RigidBodySpec = spec_by_id
                .get(obj.id.as_str())
                .or_else(|| spec_by_id.get(base_id))
                .and_then(|so| so.rigid_body.clone())
                .unwrap_or_default();

            let body_type = if obj.is_static_support {
                RigidBodyType::Static
            } else {
                rb_spec.body_type
            };

            let shape_entry = build_physics_shape(obj);
            let mut rb_builder = match body_type {
                RigidBodyType::Static => RigidBodyBuilder::fixed(),
                RigidBodyType::Kinematic => RigidBodyBuilder::kinematic_position_based(),
                RigidBodyType::Dynamic => RigidBodyBuilder::dynamic()
                    .ccd_enabled(true)
                    .linear_damping(rb_spec.linear_damping.max(0.0))
                    .angular_damping(rb_spec.angular_damping.max(0.0))
                    .linvel(Vector::new(
                        rb_spec.initial_linear_velocity[0],
                        rb_spec.initial_linear_velocity[1],
                        rb_spec.initial_linear_velocity[2],
                    ))
                    .angvel(Vector::new(
                        rb_spec.initial_angular_velocity[0],
                        rb_spec.initial_angular_velocity[1],
                        rb_spec.initial_angular_velocity[2],
                    )),
            };
            rb_builder = rb_builder.pose(shape_entry.pose);

            let handle = bodies.insert(rb_builder.build());

            // Use closed convex surrogate for dynamic non-convex TriMeshes to ensure reliable Rapier contacts
            let collider_shape = if matches!(body_type, RigidBodyType::Dynamic) {
                shape_entry.convex_fallback.unwrap_or(shape_entry.shape)
            } else {
                shape_entry.shape
            };

            let col = ColliderBuilder::new(collider_shape)
                .mass(rb_spec.mass.max(1e-3))
                .friction(rb_spec.friction.max(0.0))
                .restitution(rb_spec.restitution.clamp(0.0, 1.0))
                .contact_skin(5e-5)
                .build();
            colliders.insert_with_parent(col, handle, &mut bodies);

            if matches!(body_type, RigidBodyType::Dynamic) {
                dynamic_entries.push((slot, handle));
            }
        }

        let mut params = IntegrationParameters {
            dt,
            num_solver_iterations: 8,
            num_internal_pgs_iterations: 2,
            num_internal_stabilization_iterations: 2,
            normalized_allowed_linear_error: 1e-5,
            normalized_prediction_distance: 0.005,
            ..Default::default()
        };
        params.min_ccd_dt = (dt / 10.0).max(1e-6);

        Ok(Self {
            pipeline: PhysicsPipeline::new(),
            gravity: Vector::new(gravity[0], gravity[1], gravity[2]),
            params,
            islands: IslandManager::new(),
            broad_phase: BroadPhaseBvh::new(),
            narrow_phase: NarrowPhase::new(),
            bodies,
            colliders,
            impulse_joints: ImpulseJointSet::new(),
            multibody_joints: MultibodyJointSet::new(),
            soft_bodies: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            dynamic_entries,
        })
    }

    fn step_once(&mut self) {
        self.pipeline.step(
            self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multibody_joints,
            &mut self.soft_bodies,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }
}

pub fn settle_scene(
    scene: &SceneDocument,
    objects: &mut [ResolvedObject],
    duration_s: f32,
    substeps_per_sec: u32,
    gravity: [f32; 3],
) -> Result<SettleReport, PhysicsError> {
    let t0 = Instant::now();
    let substeps = substeps_per_sec.clamp(30, 480);
    let dur = duration_s.clamp(0.05, 30.0);
    let dt = 1.0 / substeps as f32;
    let max_steps = ((dur * substeps as f32).ceil() as u32).max(1);
    let min_steps_before_early_stop = (0.3 * substeps as f32).ceil() as u32;
    let required_calm_steps = (0.25 * substeps as f32).ceil() as u32;

    let mut world = SimWorld::from_scene(scene, objects, dt, gravity)?;
    let mut calm_streak = 0u32;
    let mut steps_simulated = 0u32;

    for step in 0..max_steps {
        world.step_once();
        steps_simulated = step + 1;

        let all_calm = world.dynamic_entries.iter().all(|&(_, h)| {
            if let Some(rb) = world.bodies.get(h) {
                rb.linvel().length() < 5e-3 && rb.angvel().length() < 5e-3
            } else {
                true
            }
        });
        if all_calm {
            calm_streak += 1;
            if step >= min_steps_before_early_stop && calm_streak >= required_calm_steps {
                break;
            }
        } else {
            calm_streak = 0;
        }
    }

    let mut settled_poses = Vec::with_capacity(world.dynamic_entries.len());
    let mut settled_all = true;
    for &(slot, h) in &world.dynamic_entries {
        if let Some(rb) = world.bodies.get(h) {
            let (pos, rot_deg) = pose_to_pos_rot_deg(rb.position());
            let lin = rb.linvel().length();
            let ang = rb.angvel().length();
            let is_settled = lin < 0.02 && ang < 0.02;
            if !is_settled {
                settled_all = false;
            }
            objects[slot].transform.position = pos;
            objects[slot].transform.rotation_deg = rot_deg;
            objects[slot].recompute_world_bounds();

            settled_poses.push(SettledObjectPose {
                id: objects[slot].id.clone(),
                position: pos,
                rotation_deg: rot_deg,
                settled: is_settled,
                linear_speed: lin,
                angular_speed: ang,
            });
        }
    }

    Ok(SettleReport {
        timing_ms: t0.elapsed().as_secs_f64() * 1000.0,
        steps_simulated,
        settled_all,
        objects: settled_poses,
    })
}

pub fn bake_scene_physics(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    duration_s: f32,
    fps: f32,
    substeps_per_sec: u32,
    gravity: [f32; 3],
) -> Result<BakePhysicsReport, PhysicsError> {
    let t0 = Instant::now();
    let clean_fps = fps.clamp(1.0, 120.0);
    let dur = duration_s.clamp(0.05, 30.0);
    let sub_per_frame = ((substeps_per_sec.clamp(30, 480) as f32) / clean_fps)
        .round()
        .max(1.0) as u32;
    let dt = 1.0 / (clean_fps * sub_per_frame as f32);
    let total_frames = ((dur * clean_fps).round() as u32).max(1);

    let world = &mut SimWorld::from_scene(scene, objects, dt, gravity)?;
    let n_dyn = world.dynamic_entries.len();
    let mut pos_kfs: Vec<Vec<Keyframe<[f32; 3]>>> = vec![Vec::with_capacity(total_frames as usize + 1); n_dyn];
    let mut rot_kfs: Vec<Vec<Keyframe<[f32; 3]>>> = vec![Vec::with_capacity(total_frames as usize + 1); n_dyn];

    let record_frame = |frame_idx: u32,
                        world: &SimWorld,
                        pos_kfs: &mut [Vec<Keyframe<[f32; 3]>>],
                        rot_kfs: &mut [Vec<Keyframe<[f32; 3]>>]| {
        let time_s = frame_idx as f32 / clean_fps;
        for (i, &(_, h)) in world.dynamic_entries.iter().enumerate() {
            if let Some(rb) = world.bodies.get(h) {
                let (pos, rot_deg) = pose_to_pos_rot_deg(rb.position());
                pos_kfs[i].push(Keyframe {
                    time_s,
                    value: pos,
                    easing: EasingSpec::Linear,
                });
                rot_kfs[i].push(Keyframe {
                    time_s,
                    value: rot_deg,
                    easing: EasingSpec::Linear,
                });
            }
        }
    };

    record_frame(0, world, &mut pos_kfs, &mut rot_kfs);
    for frame_idx in 1..=total_frames {
        for _ in 0..sub_per_frame {
            world.step_once();
        }
        record_frame(frame_idx, world, &mut pos_kfs, &mut rot_kfs);
    }

    let mut tracks = Vec::with_capacity(n_dyn * 2);
    for (i, &(slot, _)) in world.dynamic_entries.iter().enumerate() {
        let obj_id = objects[slot].id.clone();
        tracks.push(AnimationTrackSpec::ObjectPosition {
            object_id: obj_id.clone(),
            keyframes: std::mem::take(&mut pos_kfs[i]),
        });
        tracks.push(AnimationTrackSpec::ObjectRotationDeg {
            object_id: obj_id,
            keyframes: std::mem::take(&mut rot_kfs[i]),
        });
    }

    Ok(BakePhysicsReport {
        timing_ms: t0.elapsed().as_secs_f64() * 1000.0,
        fps: clean_fps,
        frame_count: total_frames + 1,
        tracks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::{analyze_supports, detect_collisions, SupportStatus};
    use prismx_geom::resolve_scene_objects;
    use prismx_ir::{GeometrySpec, SceneObject, TransformSpec};

    #[test]
    fn settle_drops_tilted_box_and_sphere_cleanly_with_zero_collisions_and_gaps() {
        let mut scene = SceneDocument::default();
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane {
                width: 20.0,
                depth: 20.0,
            },
            is_static_support: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "box".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 0.6, 1.0],
            },
            transform: TransformSpec {
                position: [-1.0, 1.8, 0.0],
                rotation_deg: [12.0, 25.0, 18.0],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "ball".into(),
            geometry: GeometrySpec::Sphere {
                radius: 0.4,
                segments: 16,
                rings: 8,
            },
            transform: TransformSpec {
                position: [1.2, 2.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "machined".into(),
            geometry: GeometrySpec::Csg {
                op: prismx_ir::CsgOp::Difference,
                left: Box::new(prismx_ir::CsgOperand {
                    geometry: GeometrySpec::BevelBox {
                        size: [1.0, 0.8, 1.0],
                        bevel_radius: 0.06,
                        bevel_segments: 2,
                    },
                    transform: TransformSpec::default(),
                }),
                right: Box::new(prismx_ir::CsgOperand {
                    geometry: GeometrySpec::Cylinder {
                        radius_top: 0.25,
                        radius_bottom: 0.25,
                        height: 1.2,
                        segments: 16,
                    },
                    transform: TransformSpec::default(),
                }),
            },
            transform: TransformSpec {
                position: [0.0, 1.6, -2.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let mut objects = resolve_scene_objects(&scene, None).unwrap();
        let report = settle_scene(&scene, &mut objects, 3.0, 120, [0.0, -9.81, 0.0]).unwrap();
        assert!(report.settled_all, "bodies did not settle: {report:?}");

        let collisions = detect_collisions(&objects);
        assert!(collisions.is_empty(), "settled scene had collisions: {collisions:?}");

        let supports = analyze_supports(&objects);
        for sup in &supports {
            if sup.object_id != "floor" {
                assert_eq!(
                    sup.support_status,
                    SupportStatus::Resting,
                    "{} was {:?}",
                    sup.object_id,
                    sup
                );
                assert!(
                    sup.vertical_gap_mm.unwrap().abs() < 1.0,
                    "{} gap_mm={:?}",
                    sup.object_id,
                    sup.vertical_gap_mm
                );
            }
        }
    }

    #[test]
    fn bake_physics_produces_deterministic_repeatable_tracks() {
        let mut scene = SceneDocument::default();
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane {
                width: 10.0,
                depth: 10.0,
            },
            is_static_support: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "cube".into(),
            geometry: GeometrySpec::Box {
                size: [0.5, 0.5, 0.5],
            },
            transform: TransformSpec {
                position: [0.0, 2.0, 0.0],
                rotation_deg: [15.0, 0.0, 10.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let objs = resolve_scene_objects(&scene, None).unwrap();
        let b1 = bake_scene_physics(&scene, &objs, 1.0, 24.0, 120, [0.0, -9.81, 0.0]).unwrap();
        let b2 = bake_scene_physics(&scene, &objs, 1.0, 24.0, 120, [0.0, -9.81, 0.0]).unwrap();
        assert_eq!(b1.frame_count, 25);
        assert_eq!(b1.tracks.len(), 2);
        let j1 = serde_json::to_string(&b1.tracks).unwrap();
        let j2 = serde_json::to_string(&b2.tracks).unwrap();
        assert_eq!(j1, j2, "physics bake must be deterministic");
    }
}
