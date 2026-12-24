use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_scene_id() -> String {
    "scene".to_string()
}

fn default_width() -> u32 {
    1280
}

fn default_height() -> u32 {
    720
}

fn default_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_fov_y_deg() -> f32 {
    45.0
}

fn default_near() -> f32 {
    0.05
}

fn default_far() -> f32 {
    500.0
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_forward_axis() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}

fn default_true() -> bool {
    true
}

fn default_360() -> f32 {
    360.0
}

fn default_bevel_segments() -> u32 {
    2
}

fn default_bevel_radius() -> f32 {
    0.05
}

fn default_text_depth() -> f32 {
    0.2
}

fn default_curve_steps() -> u32 {
    8
}

fn default_sensor_height() -> f32 {
    24.0
}

fn default_fps() -> f32 {
    24.0
}

fn default_motion_blur_subframes() -> u32 {
    1
}

fn default_restitution() -> f32 {
    0.15
}

fn default_friction() -> f32 {
    0.6
}

fn default_one() -> f32 {
    1.0
}

fn default_denoise_iterations() -> u32 {
    3
}

fn default_noise_octaves() -> u32 {
    4
}

fn default_base_color() -> [f32; 4] {
    [0.8, 0.8, 0.8, 1.0]
}

fn default_roughness() -> f32 {
    0.5
}

fn default_ior() -> f32 {
    1.5
}

fn default_white() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_sphere_segments() -> u32 {
    32
}

fn default_sphere_rings() -> u32 {
    16
}

fn default_torus_major_segments() -> u32 {
    32
}

fn default_torus_minor_segments() -> u32 {
    16
}

fn default_spot_inner_deg() -> f32 {
    20.0
}

fn default_spot_outer_deg() -> f32 {
    35.0
}

fn default_samples() -> u32 {
    32
}

fn default_max_bounces() -> u32 {
    6
}

fn default_indirect_clamp() -> f32 {
    10.0
}

fn default_bitrate_kbps() -> u32 {
    4000
}

/// Complete declarative 3D scene document (Right-Handed, +Y up, -Z camera forward, SI meters).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneDocument {
    #[serde(default = "default_scene_id")]
    pub id: String,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default)]
    pub environment: EnvironmentSpec,
    #[serde(default)]
    pub camera: CameraSpec,
    #[serde(default)]
    pub lights: Vec<LightSpec>,
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialSpec>,
    #[serde(default)]
    pub objects: Vec<SceneObject>,
    #[serde(default)]
    pub constraints: Vec<SpatialConstraintSpec>,
    #[serde(default)]
    pub timeline: TimelineSpec,
    #[serde(default)]
    pub animations: Vec<AnimationTrackSpec>,
}

impl Default for SceneDocument {
    fn default() -> Self {
        Self {
            id: default_scene_id(),
            width: default_width(),
            height: default_height(),
            environment: EnvironmentSpec::default(),
            camera: CameraSpec::default(),
            lights: Vec::new(),
            materials: BTreeMap::new(),
            objects: Vec::new(),
            constraints: Vec::new(),
            timeline: TimelineSpec::default(),
            animations: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EnvironmentSpec {
    Solid {
        #[serde(default = "default_env_color")]
        color: [f32; 3],
    },
    Transparent,
    Gradient {
        #[serde(default = "default_zenith")]
        zenith: [f32; 3],
        #[serde(default = "default_horizon")]
        horizon: [f32; 3],
        #[serde(default = "default_ground")]
        ground: [f32; 3],
    },
    Hdri {
        path: String,
        #[serde(default = "default_one")]
        intensity: f32,
        #[serde(default)]
        rotation_deg: f32,
    },
}

fn default_env_color() -> [f32; 3] {
    [0.08, 0.09, 0.11]
}
fn default_zenith() -> [f32; 3] {
    [0.25, 0.42, 0.72]
}
fn default_horizon() -> [f32; 3] {
    [0.65, 0.73, 0.84]
}
fn default_ground() -> [f32; 3] {
    [0.12, 0.11, 0.10]
}

impl Default for EnvironmentSpec {
    fn default() -> Self {
        Self::Gradient {
            zenith: default_zenith(),
            horizon: default_horizon(),
            ground: default_ground(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraSpec {
    pub position: [f32; 3],
    pub target: [f32; 3],
    #[serde(default = "default_up")]
    pub up: [f32; 3],
    #[serde(default = "default_fov_y_deg")]
    pub fov_y_deg: f32,
    #[serde(default = "default_near")]
    pub near: f32,
    #[serde(default = "default_far")]
    pub far: f32,
    #[serde(default)]
    pub focal_length_mm: Option<f32>,
    #[serde(default = "default_sensor_height")]
    pub sensor_height_mm: f32,
    #[serde(default)]
    pub f_stop: Option<f32>,
    #[serde(default)]
    pub focus_distance_m: Option<f32>,
    #[serde(default)]
    pub focus_target_id: Option<String>,
    #[serde(default)]
    pub shutter_angle_deg: f32,
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.5, 0.0],
            up: default_up(),
            fov_y_deg: default_fov_y_deg(),
            near: default_near(),
            far: default_far(),
            focal_length_mm: None,
            sensor_height_mm: default_sensor_height(),
            f_stop: None,
            focus_distance_m: None,
            focus_target_id: None,
            shutter_angle_deg: 0.0,
        }
    }
}

impl CameraSpec {
    pub fn effective_fov_y_deg(&self) -> f32 {
        if let Some(f) = self.focal_length_mm {
            let h = if self.sensor_height_mm.is_finite() && self.sensor_height_mm > 0.0 {
                self.sensor_height_mm
            } else {
                24.0
            };
            if f.is_finite() && f >= 1.0 {
                return (2.0 * (h / (2.0 * f)).atan()).to_degrees().clamp(1.0, 179.0);
            }
        }
        self.fov_y_deg
    }

    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(
            Vec3::from_array(self.position),
            Vec3::from_array(self.target),
            Vec3::from_array(self.up).normalize_or_zero(),
        )
    }

    /// WebGPU/wgpu perspective matrix (Right-Handed, +Y up, Z in [0, 1]).
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(
            self.effective_fov_y_deg().to_radians(),
            aspect.max(1e-4),
            self.near,
            self.far,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LightSpec {
    Directional {
        direction: [f32; 3],
        #[serde(default = "default_white")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        intensity: f32,
    },
    Point {
        position: [f32; 3],
        #[serde(default = "default_white")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        intensity: f32,
    },
    Spot {
        position: [f32; 3],
        target: [f32; 3],
        #[serde(default = "default_white")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        intensity: f32,
        #[serde(default = "default_spot_inner_deg")]
        inner_cone_deg: f32,
        #[serde(default = "default_spot_outer_deg")]
        outer_cone_deg: f32,
    },
    Area {
        position: [f32; 3],
        target: [f32; 3],
        width: f32,
        height: f32,
        #[serde(default = "default_white")]
        color: [f32; 3],
        #[serde(default = "default_one")]
        intensity: f32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProceduralTextureSpec {
    Checker {
        #[serde(default = "default_checker_a")]
        color_a: [f32; 3],
        #[serde(default = "default_checker_b")]
        color_b: [f32; 3],
        #[serde(default = "default_one")]
        scale: f32,
    },
    Noise {
        #[serde(default = "default_checker_a")]
        color_a: [f32; 3],
        #[serde(default = "default_checker_b")]
        color_b: [f32; 3],
        #[serde(default = "default_one")]
        scale: f32,
        #[serde(default = "default_noise_octaves")]
        octaves: u32,
    },
    Gradient {
        #[serde(default = "default_checker_a")]
        color_a: [f32; 3],
        #[serde(default = "default_checker_b")]
        color_b: [f32; 3],
        #[serde(default = "default_align_axis_y")]
        axis: AlignAxis,
    },
}

fn default_checker_a() -> [f32; 3] {
    [0.15, 0.15, 0.17]
}

fn default_checker_b() -> [f32; 3] {
    [0.85, 0.85, 0.88]
}

fn default_align_axis_y() -> AlignAxis {
    AlignAxis::Y
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialSpec {
    #[serde(default = "default_base_color")]
    pub base_color: [f32; 4],
    #[serde(default)]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    #[serde(default)]
    pub emissive: [f32; 3],
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default)]
    pub clearcoat: f32,
    #[serde(default)]
    pub subsurface: f32,
    #[serde(default)]
    pub subsurface_color: Option<[f32; 3]>,
    #[serde(default)]
    pub sheen: f32,
    #[serde(default = "default_white")]
    pub sheen_tint: [f32; 3],
    #[serde(default)]
    pub base_color_texture: Option<String>,
    #[serde(default)]
    pub procedural_texture: Option<ProceduralTextureSpec>,
}

impl Default for MaterialSpec {
    fn default() -> Self {
        Self {
            base_color: default_base_color(),
            metallic: 0.0,
            roughness: default_roughness(),
            emissive: [0.0, 0.0, 0.0],
            ior: default_ior(),
            transmission: 0.0,
            clearcoat: 0.0,
            subsurface: 0.0,
            subsurface_color: None,
            sheen: 0.0,
            sheen_tint: default_white(),
            base_color_texture: None,
            procedural_texture: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UpAxis {
    #[default]
    YUp,
    ZUp,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GeometrySpec {
    Box {
        size: [f32; 3],
    },
    Sphere {
        radius: f32,
        #[serde(default = "default_sphere_segments")]
        segments: u32,
        #[serde(default = "default_sphere_rings")]
        rings: u32,
    },
    Cylinder {
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        #[serde(default = "default_sphere_segments")]
        segments: u32,
    },
    Plane {
        width: f32,
        depth: f32,
    },
    Cone {
        radius: f32,
        height: f32,
        #[serde(default = "default_sphere_segments")]
        segments: u32,
    },
    Torus {
        major_radius: f32,
        minor_radius: f32,
        #[serde(default = "default_torus_major_segments")]
        major_segments: u32,
        #[serde(default = "default_torus_minor_segments")]
        minor_segments: u32,
    },
    Gltf {
        path: String,
        #[serde(default)]
        node: Option<String>,
        #[serde(default)]
        up_axis: UpAxis,
    },
    Obj {
        path: String,
        #[serde(default)]
        up_axis: UpAxis,
    },
    Extrude {
        profile: Vec<[f32; 2]>,
        #[serde(default)]
        holes: Vec<Vec<[f32; 2]>>,
        depth: f32,
        #[serde(default)]
        bevel_size: f32,
        #[serde(default = "default_bevel_segments")]
        bevel_segments: u32,
    },
    Lathe {
        profile: Vec<[f32; 2]>,
        #[serde(default = "default_sphere_segments")]
        segments: u32,
        #[serde(default)]
        phi_start_deg: f32,
        #[serde(default = "default_360")]
        phi_length_deg: f32,
    },
    Sweep {
        profile: Vec<[f32; 2]>,
        path: Vec<[f32; 3]>,
        #[serde(default)]
        closed_path: bool,
        #[serde(default = "default_one")]
        scale_end: f32,
        #[serde(default)]
        twist_deg: f32,
    },
    BevelBox {
        size: [f32; 3],
        #[serde(default = "default_bevel_radius")]
        bevel_radius: f32,
        #[serde(default = "default_bevel_segments")]
        bevel_segments: u32,
    },
    #[serde(rename = "text_3d")]
    Text3D {
        text: String,
        #[serde(default)]
        font_path: Option<String>,
        #[serde(default)]
        font_family: Option<String>,
        #[serde(default = "default_one")]
        size_m: f32,
        #[serde(default = "default_text_depth")]
        depth: f32,
        #[serde(default)]
        bevel_size: f32,
        #[serde(default = "default_curve_steps")]
        curve_steps: u32,
        #[serde(default)]
        letter_spacing: f32,
    },
    Csg {
        op: CsgOp,
        left: Box<CsgOperand>,
        right: Box<CsgOperand>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CsgOp {
    Union,
    Difference,
    Intersection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CsgOperand {
    pub geometry: GeometrySpec,
    #[serde(default)]
    pub transform: TransformSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ArrayPatternSpec {
    Linear {
        count: u32,
        offset: [f32; 3],
    },
    Grid {
        count_x: u32,
        count_y: u32,
        count_z: u32,
        spacing: [f32; 3],
    },
    Radial {
        count: u32,
        radius: f32,
        #[serde(default = "default_align_axis_y")]
        axis: AlignAxis,
        #[serde(default = "default_360")]
        angle_deg: f32,
        #[serde(default = "default_true")]
        align_to_center: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RigidBodyType {
    #[default]
    Dynamic,
    Static,
    Kinematic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigidBodySpec {
    #[serde(default)]
    pub body_type: RigidBodyType,
    #[serde(default = "default_one")]
    pub mass: f32,
    #[serde(default = "default_restitution")]
    pub restitution: f32,
    #[serde(default = "default_friction")]
    pub friction: f32,
    #[serde(default)]
    pub linear_damping: f32,
    #[serde(default)]
    pub angular_damping: f32,
    #[serde(default)]
    pub initial_linear_velocity: [f32; 3],
    #[serde(default)]
    pub initial_angular_velocity: [f32; 3],
}

impl Default for RigidBodySpec {
    fn default() -> Self {
        Self {
            body_type: RigidBodyType::Dynamic,
            mass: default_one(),
            restitution: default_restitution(),
            friction: default_friction(),
            linear_damping: 0.0,
            angular_damping: 0.0,
            initial_linear_velocity: [0.0, 0.0, 0.0],
            initial_angular_velocity: [0.0, 0.0, 0.0],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineSpec {
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default)]
    pub duration_s: f32,
}

impl Default for TimelineSpec {
    fn default() -> Self {
        Self {
            fps: default_fps(),
            duration_s: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EasingSpec {
    #[default]
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    Step,
    CubicBezier {
        p1: [f32; 2],
        p2: [f32; 2],
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Keyframe<T> {
    pub time_s: f32,
    pub value: T,
    #[serde(default)]
    pub easing: EasingSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnimationTrackSpec {
    ObjectPosition {
        object_id: String,
        keyframes: Vec<Keyframe<[f32; 3]>>,
    },
    ObjectRotationDeg {
        object_id: String,
        keyframes: Vec<Keyframe<[f32; 3]>>,
    },
    ObjectScale {
        object_id: String,
        keyframes: Vec<Keyframe<[f32; 3]>>,
    },
    ObjectMorphWeight {
        object_id: String,
        target_index: usize,
        keyframes: Vec<Keyframe<f32>>,
    },
    MaterialBaseColor {
        material_id: String,
        keyframes: Vec<Keyframe<[f32; 4]>>,
    },
    MaterialRoughness {
        material_id: String,
        keyframes: Vec<Keyframe<f32>>,
    },
    LightIntensity {
        light_index: usize,
        keyframes: Vec<Keyframe<f32>>,
    },
    CameraPosition {
        keyframes: Vec<Keyframe<[f32; 3]>>,
    },
    CameraTarget {
        keyframes: Vec<Keyframe<[f32; 3]>>,
    },
    CameraFocalLength {
        keyframes: Vec<Keyframe<f32>>,
    },
    CameraOrbit {
        target: [f32; 3],
        radius: f32,
        elevation_deg: f32,
        start_azimuth_deg: f32,
        end_azimuth_deg: f32,
        start_time_s: f32,
        end_time_s: f32,
        #[serde(default)]
        easing: EasingSpec,
    },
    CameraSpline {
        points: Vec<[f32; 3]>,
        start_time_s: f32,
        end_time_s: f32,
        #[serde(default)]
        closed: bool,
        #[serde(default)]
        easing: EasingSpec,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TransformSpec {
    #[serde(default)]
    pub position: [f32; 3],
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
}

impl Default for TransformSpec {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            rotation_deg: [0.0, 0.0, 0.0],
            scale: default_scale(),
        }
    }
}

impl TransformSpec {
    pub fn rotation_quat(&self) -> Quat {
        Quat::from_euler(
            EulerRot::ZYX,
            self.rotation_deg[2].to_radians(),
            self.rotation_deg[1].to_radians(),
            self.rotation_deg[0].to_radians(),
        )
    }

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            Vec3::from_array(self.scale),
            self.rotation_quat(),
            Vec3::from_array(self.position),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneObject {
    pub id: String,
    pub geometry: GeometrySpec,
    #[serde(default)]
    pub material: Option<String>,
    #[serde(default)]
    pub transform: TransformSpec,
    #[serde(default = "default_forward_axis")]
    pub forward_axis: [f32; 3],
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default)]
    pub is_static_support: bool,
    #[serde(default)]
    pub is_shadow_catcher: bool,
    #[serde(default)]
    pub instances: Vec<TransformSpec>,
    #[serde(default)]
    pub array_pattern: Option<ArrayPatternSpec>,
    #[serde(default)]
    pub rigid_body: Option<RigidBodySpec>,
    #[serde(default)]
    pub animation_clip: Option<String>,
    #[serde(default)]
    pub animation_time_s: Option<f32>,
    #[serde(default)]
    pub morph_weights: Vec<f32>,
}

impl Default for SceneObject {
    fn default() -> Self {
        Self {
            id: String::new(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            material: None,
            transform: TransformSpec::default(),
            forward_axis: default_forward_axis(),
            visible: true,
            is_static_support: false,
            is_shadow_catcher: false,
            instances: Vec::new(),
            array_pattern: None,
            rigid_body: None,
            animation_clip: None,
            animation_time_s: None,
            morph_weights: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignAxis {
    X,
    Y,
    Z,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlignAnchor {
    Min,
    Center,
    Max,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SpatialConstraintSpec {
    PlaceOn {
        object_id: String,
        target_id: String,
        #[serde(default)]
        offset_y: f32,
        #[serde(default)]
        align_xz: bool,
    },
    AlignTo {
        object_id: String,
        target_id: String,
        axis: AlignAxis,
        anchor: AlignAnchor,
    },
    FaceToward {
        object_id: String,
        #[serde(default)]
        target_id: Option<String>,
        #[serde(default)]
        point: Option<[f32; 3]>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RenderBackend {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RenderEngine {
    #[default]
    Raster,
    PathTrace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneMapper {
    #[default]
    #[serde(rename = "agx")]
    AgX,
    Aces,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Png,
    #[serde(rename = "png16")]
    Png16,
    Exr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AovPass {
    Beauty,
    Alpha,
    ShadowCatcher,
    Depth,
    Normal,
    ObjectId,
}

impl AovPass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Beauty => "beauty",
            Self::Alpha => "alpha",
            Self::ShadowCatcher => "shadow_catcher",
            Self::Depth => "depth",
            Self::Normal => "normal",
            Self::ObjectId => "object_id",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VideoFormat {
    #[default]
    Mp4,
    Webm,
    WebmAlpha,
    PngSequence,
    #[serde(rename = "png16_sequence")]
    Png16Sequence,
    ExrSequence,
    #[serde(rename = "sidecar_vp9_alpha")]
    SidecarVp9Alpha,
    #[serde(rename = "sidecar_prores4444")]
    SidecarProres4444,
    #[serde(rename = "sidecar_mp4")]
    SidecarMp4,
}

impl VideoFormat {
    pub fn uses_yuv420(self) -> bool {
        matches!(
            self,
            Self::Mp4 | Self::Webm | Self::WebmAlpha | Self::SidecarVp9Alpha | Self::SidecarMp4
        )
    }

    pub fn is_sequence(self) -> bool {
        matches!(
            self,
            Self::PngSequence | Self::Png16Sequence | Self::ExrSequence
        )
    }

    pub fn has_alpha(self) -> bool {
        matches!(
            self,
            Self::WebmAlpha
                | Self::PngSequence
                | Self::Png16Sequence
                | Self::ExrSequence
                | Self::SidecarVp9Alpha
                | Self::SidecarProres4444
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderStillOptions {
    #[serde(default)]
    pub engine: RenderEngine,
    #[serde(default)]
    pub backend: RenderBackend,
    #[serde(default = "default_samples")]
    pub samples: u32,
    #[serde(default = "default_max_bounces")]
    pub max_bounces: u32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_indirect_clamp")]
    pub indirect_clamp: f32,
    #[serde(default)]
    pub denoise: bool,
    #[serde(default = "default_denoise_iterations")]
    pub denoise_iterations: u32,
    #[serde(default)]
    pub tone_mapper: ToneMapper,
    #[serde(default)]
    pub format: OutputFormat,
    #[serde(default)]
    pub time_s: Option<f32>,
    #[serde(default)]
    pub frame: Option<u32>,
    #[serde(default = "default_motion_blur_subframes")]
    pub motion_blur_subframes: u32,
    #[serde(default)]
    pub aovs: Vec<AovPass>,
    #[serde(default)]
    pub aov_dir: Option<String>,
    #[serde(default)]
    pub write_manifest: bool,
    #[serde(default)]
    pub depth_max_m: Option<f32>,
    pub output_path: String,
}

impl Default for RenderStillOptions {
    fn default() -> Self {
        Self {
            engine: RenderEngine::default(),
            backend: RenderBackend::default(),
            samples: default_samples(),
            max_bounces: default_max_bounces(),
            seed: 0,
            indirect_clamp: default_indirect_clamp(),
            denoise: false,
            denoise_iterations: default_denoise_iterations(),
            tone_mapper: ToneMapper::default(),
            format: OutputFormat::default(),
            time_s: None,
            frame: None,
            motion_blur_subframes: default_motion_blur_subframes(),
            aovs: Vec::new(),
            aov_dir: None,
            write_manifest: false,
            depth_max_m: None,
            output_path: "frame.png".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderVideoOptions {
    #[serde(default)]
    pub engine: RenderEngine,
    #[serde(default)]
    pub backend: RenderBackend,
    #[serde(default = "default_samples")]
    pub samples: u32,
    #[serde(default = "default_max_bounces")]
    pub max_bounces: u32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_indirect_clamp")]
    pub indirect_clamp: f32,
    #[serde(default)]
    pub denoise: bool,
    #[serde(default = "default_denoise_iterations")]
    pub denoise_iterations: u32,
    #[serde(default)]
    pub tone_mapper: ToneMapper,
    #[serde(default = "default_motion_blur_subframes")]
    pub motion_blur_subframes: u32,
    #[serde(default)]
    pub format: VideoFormat,
    pub output_path: String,
    #[serde(default)]
    pub start_frame: u32,
    #[serde(default)]
    pub end_frame: Option<u32>,
    #[serde(default)]
    pub fps: Option<f32>,
    #[serde(default = "default_bitrate_kbps")]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub aovs: Vec<AovPass>,
    #[serde(default)]
    pub aov_format: OutputFormat,
    #[serde(default)]
    pub aov_dir: Option<String>,
    #[serde(default)]
    pub write_manifest: bool,
    #[serde(default)]
    pub depth_max_m: Option<f32>,
    #[serde(default)]
    pub ffmpeg_path: Option<String>,
}

impl Default for RenderVideoOptions {
    fn default() -> Self {
        Self {
            engine: RenderEngine::default(),
            backend: RenderBackend::default(),
            samples: default_samples(),
            max_bounces: default_max_bounces(),
            seed: 0,
            indirect_clamp: default_indirect_clamp(),
            denoise: false,
            denoise_iterations: default_denoise_iterations(),
            tone_mapper: ToneMapper::default(),
            motion_blur_subframes: default_motion_blur_subframes(),
            format: VideoFormat::default(),
            output_path: "out.mp4".to_string(),
            start_frame: 0,
            end_frame: None,
            fps: None,
            bitrate_kbps: default_bitrate_kbps(),
            aovs: Vec::new(),
            aov_format: OutputFormat::Png,
            aov_dir: None,
            write_manifest: false,
            depth_max_m: None,
            ffmpeg_path: None,
        }
    }
}
