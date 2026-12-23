pub mod query;
pub mod shapes;
pub mod sim;
pub mod solver;

pub use query::{
    analyze_supports, detect_collisions, CollisionContact, SupportAnalysis, SupportStatus,
};
pub use shapes::{to_parry_pose, PhysicsShapeEntry};
pub use sim::{bake_scene_physics, settle_scene, BakePhysicsReport, SettleReport, SettledObjectPose};
pub use solver::solve_scene_constraints;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("constraint error: {0}")]
    ConstraintError(String),
}
