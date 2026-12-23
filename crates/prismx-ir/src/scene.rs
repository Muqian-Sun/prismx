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
        }
    }
}

impl CameraSpec {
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
            self.fov_y_deg.to_radians(),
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
    Exr,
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
    pub output_path: String,
}
