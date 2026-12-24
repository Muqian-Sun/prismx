pub mod animate;
pub mod protocol;
pub mod scene;
pub mod validate;

pub use animate::{compute_effective_duration_s, eval_catmull_rom, eval_easing, evaluate_scene_at};
pub use protocol::{decode_request, Diagnostic, ProtocolRequest, RuntimeCommand, PROTOCOL_MAGIC, PROTOCOL_VERSION};
pub use scene::{
    AlignAnchor, AlignAxis, AnimationTrackSpec, AovPass, ArrayPatternSpec, CameraSpec, CsgOp,
    CsgOperand, EasingSpec, EnvironmentSpec, GeometrySpec, Keyframe, LightSpec, MaterialSpec,
    OutputFormat, ProceduralTextureSpec, RenderBackend, RenderEngine, RenderStillOptions,
    RenderVideoOptions, RigidBodySpec, RigidBodyType, SceneDocument, SceneObject,
    SpatialConstraintSpec, TimelineSpec, ToneMapper, TransformSpec, UpAxis, VideoFormat,
};
pub use validate::{validate_render_video_options, validate_scene};
