"""Public typed dictionaries and literals for the prismx Python SDK."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

RenderBackend = Literal["auto", "gpu", "cpu"]
RenderEngine = Literal["raster", "path_trace"]
ToneMapper = Literal["agx", "aces", "linear"]
OutputFormat = Literal["png", "png16", "exr"]
AovPass = Literal["beauty", "alpha", "shadow_catcher", "depth", "normal", "object_id"]
VideoFormat = Literal[
    "mp4",
    "webm",
    "webm_alpha",
    "png_sequence",
    "png16_sequence",
    "exr_sequence",
    "sidecar_vp9_alpha",
    "sidecar_prores4444",
    "sidecar_mp4",
]
UpAxis = Literal["y_up", "z_up"]
AlignAxis = Literal["x", "y", "z"]
AlignAnchor = Literal["min", "center", "max"]
CsgOp = Literal["union", "difference", "intersection"]
RigidBodyType = Literal["dynamic", "static", "kinematic"]
EasingName = Literal["linear", "ease_in", "ease_out", "ease_in_out", "step"]


class CheckerTextureSpec(TypedDict, total=False):
    type: Literal["checker"]
    color_a: list[float]
    color_b: list[float]
    scale: float


class NoiseTextureSpec(TypedDict, total=False):
    type: Literal["noise"]
    color_a: list[float]
    color_b: list[float]
    scale: float
    octaves: int


class GradientTextureSpec(TypedDict, total=False):
    type: Literal["gradient"]
    color_a: list[float]
    color_b: list[float]
    axis: AlignAxis


ProceduralTextureSpec = CheckerTextureSpec | NoiseTextureSpec | GradientTextureSpec


class AdapterSummary(TypedDict):
    name: str
    backend: str
    device_type: str
    vendor: int
    device: int
    is_hardware: bool


class HostProbeReport(TypedDict):
    engine_version: str
    protocol_version: int
    gpu_available: bool
    gpu_backend: str | None
    gpu_device: str | None
    gpu_vendor_id: int | None
    software_adapter: str | None
    adapters: list[AdapterSummary]
    cpu_cores: int
    os: str
    arch: str


class AssetInspectReport(TypedDict):
    path: str
    format: str
    size_m: list[float]
    aabb_min: list[float]
    aabb_max: list[float]
    triangle_count: int
    vertex_count: int
    node_names: list[str]
    material_names: list[str]
    has_textures: bool


class CollisionContact(TypedDict):
    object_a: str
    object_b: str
    penetration_depth_mm: float
    contact_point: list[float]
    contact_normal: list[float]


class ObjectSpatialSummary(TypedDict):
    id: str
    visible: bool
    is_static_support: bool
    world_aabb_min: list[float]
    world_aabb_max: list[float]
    size_m: list[float]
    center_m: list[float]
    volume_m3: float
    triangle_count: int
    support_id: str | None
    vertical_gap_mm: float | None
    support_status: Literal["static", "resting", "floating", "sunken", "unsupported"]
    com_over_support: bool | None


class SpatialRelation(TypedDict):
    subject_id: str
    target_id: str
    relation: str
    center_distance_m: float
    surface_distance_m: float


class SpatialWarning(TypedDict):
    code: str
    severity: str
    object_ids: list[str]
    message: str
    suggested_delta_y_m: float | None


class SpatialReport(TypedDict):
    timing_ms: float
    object_count: int
    objects: list[ObjectSpatialSummary]
    collisions: list[CollisionContact]
    relations: list[SpatialRelation]
    warnings: list[SpatialWarning]


class OccluderInfo(TypedDict):
    id: str
    occluded_pct: float


class ObjectFramingSummary(TypedDict):
    id: str
    in_frustum: bool
    screen_bbox: list[float] | None
    clipped_edges: list[str]
    clipped_area_pct: float
    frame_coverage_pct: float
    visibility_pct: float
    occluders: list[OccluderInfo]
    facing_camera_deg: float
    distance_to_camera_m: float


class FramingWarning(TypedDict):
    code: str
    severity: str
    object_id: str
    message: str


class FramingReport(TypedDict):
    timing_ms: float
    resolution: list[int]
    ray_grid: list[int]
    objects: list[ObjectFramingSummary]
    warnings: list[FramingWarning]


class ObjectLightingSummary(TypedDict):
    id: str
    is_static_support: bool
    pixel_count: int
    frame_coverage_pct: float
    mean_luminance: float
    mean_ev: float
    p10_luminance: float
    p90_luminance: float
    key_fill_ratio: float
    crushed_shadow_pct: float
    clipped_highlight_pct: float
    contrast_delta_e: float


class LightingWarning(TypedDict):
    code: str
    severity: str
    object_id: str | None
    message: str


class LightingReport(TypedDict):
    timing_ms: float
    resolution: list[int]
    samples: int
    backend_used: str
    mean_luminance: float
    median_luminance: float
    mean_ev: float
    p05_ev: float
    p95_ev: float
    dynamic_range_stops: float
    crushed_shadow_pct: float
    clipped_highlight_pct: float
    objects: list[ObjectLightingSummary]
    warnings: list[LightingWarning]


class ObjectIdLegendEntry(TypedDict):
    index: int
    id: str
    color_rgb8: list[int]
    color_hex: str


class RenderStillResult(TypedDict):
    output_path: str
    width: int
    height: int
    format: OutputFormat
    engine_used: RenderEngine
    backend_used: str
    gpu_device: str | None
    tone_mapper: ToneMapper
    elapsed_ms: float
    aovs: dict[str, str]
    manifest_path: str | None
    object_id_legend: list[ObjectIdLegendEntry]


class RenderVideoResult(TypedDict):
    output_path: str
    format: VideoFormat
    width: int
    height: int
    fps: float
    start_frame: int
    end_frame: int
    frame_count: int
    duration_s: float
    engine_used: RenderEngine
    backend_used: str
    gpu_device: str | None
    aov_dir: str | None
    aovs: dict[str, str]
    manifest_path: str | None
    elapsed_ms: float


class PreviewInfo(TypedDict):
    url: str
    host: str
    port: int


class ValidateResult(TypedDict):
    valid: bool
    diagnostics: list[dict[str, Any]]


class SettledObjectPose(TypedDict):
    id: str
    position: list[float]
    rotation_deg: list[float]
    settled: bool
    linear_speed: float
    angular_speed: float


class SettleReport(TypedDict):
    timing_ms: float
    steps_simulated: int
    settled_all: bool
    objects: list[SettledObjectPose]


class BakePhysicsReport(TypedDict):
    timing_ms: float
    fps: float
    frame_count: int
    tracks: list[dict[str, Any]]


class TimelineIssueInterval(TypedDict):
    code: str
    severity: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    object_ids: list[str]
    message: str


class TimelineReport(TypedDict):
    timing_ms: float
    fps: float
    start_frame: int
    end_frame: int
    frame_step: int
    frames_evaluated: int
    peak_collision_mm: float
    min_visibility_pct: float
    peak_camera_accel: float
    intervals: list[TimelineIssueInterval]
