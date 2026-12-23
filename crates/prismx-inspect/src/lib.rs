pub mod framing;
pub mod spatial;

pub use framing::{inspect_framing, FramingReport, ObjectFramingSummary, OccluderInfo, FramingWarning};
pub use spatial::{inspect_spatial, ObjectSpatialSummary, SpatialRelation, SpatialReport, SpatialWarning};
