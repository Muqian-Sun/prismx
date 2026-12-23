pub mod framing;
pub mod lighting;
pub mod spatial;

pub use framing::{inspect_framing, FramingReport, FramingWarning, ObjectFramingSummary, OccluderInfo};
pub use lighting::{analyze_lighting, LightingReport, LightingWarning, ObjectLightingSummary};
pub use spatial::{inspect_spatial, ObjectSpatialSummary, SpatialRelation, SpatialReport, SpatialWarning};
