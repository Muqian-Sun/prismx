pub mod query;
pub mod shapes;
pub mod solver;

pub use query::{
    analyze_supports, detect_collisions, CollisionContact, SupportAnalysis, SupportStatus,
};
pub use shapes::{to_parry_pose, PhysicsShapeEntry};
pub use solver::solve_scene_constraints;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum PhysicsError {
    #[error("constraint error: {0}")]
    ConstraintError(String),
}
