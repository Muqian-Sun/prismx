export type RenderBackend = 'auto' | 'gpu' | 'cpu';
export type RenderEngine = 'raster' | 'path_trace';
export type ToneMapper = 'agx' | 'aces' | 'linear';
export type OutputFormat = 'png' | 'png16' | 'exr';
export type AovPass = 'beauty' | 'alpha' | 'shadow_catcher' | 'depth' | 'normal' | 'object_id';
export type VideoFormat =
  | 'mp4'
  | 'webm'
  | 'webm_alpha'
  | 'png_sequence'
  | 'png16_sequence'
  | 'exr_sequence'
  | 'sidecar_vp9_alpha'
  | 'sidecar_prores4444'
  | 'sidecar_mp4';
export type UpAxis = 'y_up' | 'z_up';
export type AlignAxis = 'x' | 'y' | 'z';
export type AlignAnchor = 'min' | 'center' | 'max';
export type CsgOp = 'union' | 'difference' | 'intersection';
export type RigidBodyType = 'dynamic' | 'static' | 'kinematic';
export type EasingSpec =
  | { type: 'linear' }
  | { type: 'ease_in' }
  | { type: 'ease_out' }
  | { type: 'ease_in_out' }
  | { type: 'step' }
  | { type: 'cubic_bezier'; p1: Vec2; p2: Vec2 };
export type EasingInput = 'linear' | 'ease_in' | 'ease_out' | 'ease_in_out' | 'step' | EasingSpec;

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];

export type ProceduralTextureSpec =
  | { type: 'checker'; color_a?: Vec3; color_b?: Vec3; scale?: number }
  | { type: 'noise'; color_a?: Vec3; color_b?: Vec3; scale?: number; octaves?: number }
  | { type: 'gradient'; color_a?: Vec3; color_b?: Vec3; axis?: AlignAxis };

export interface Diagnostic {
  path: string;
  code: string;
  message: string;
}

export interface AdapterSummary {
  name: string;
  backend: string;
  device_type: string;
  vendor: number;
  device: number;
  is_hardware: boolean;
}

export interface HostProbeReport {
  engine_version: string;
  protocol_version: number;
  gpu_available: boolean;
  gpu_backend: string | null;
  gpu_device: string | null;
  gpu_vendor_id: number | null;
  software_adapter: string | null;
  adapters: AdapterSummary[];
  cpu_cores: number;
  os: string;
  arch: string;
}

export interface AssetInspectReport {
  path: string;
  format: string;
  size_m: Vec3;
  aabb_min: Vec3;
  aabb_max: Vec3;
  triangle_count: number;
  vertex_count: number;
  node_names: string[];
  material_names: string[];
  has_textures: boolean;
}

export interface CollisionContact {
  object_a: string;
  object_b: string;
  penetration_depth_mm: number;
  contact_point: Vec3;
  contact_normal: Vec3;
}

export type SupportStatus = 'static' | 'resting' | 'floating' | 'sunken' | 'unsupported';

export interface ObjectSpatialSummary {
  id: string;
  visible: boolean;
  is_static_support: boolean;
  world_aabb_min: Vec3;
  world_aabb_max: Vec3;
  size_m: Vec3;
  center_m: Vec3;
  volume_m3: number;
  triangle_count: number;
  support_id: string | null;
  vertical_gap_mm: number | null;
  support_status: SupportStatus;
  com_over_support: boolean | null;
}

export interface SpatialRelation {
  subject_id: string;
  target_id: string;
  relation: string;
  center_distance_m: number;
  surface_distance_m: number;
}

export interface SpatialWarning {
  code: string;
  severity: string;
  object_ids: string[];
  message: string;
  suggested_delta_y_m: number | null;
}

export interface SpatialReport {
  timing_ms: number;
  object_count: number;
  objects: ObjectSpatialSummary[];
  collisions: CollisionContact[];
  relations: SpatialRelation[];
  warnings: SpatialWarning[];
}

export interface OccluderInfo {
  id: string;
  occluded_pct: number;
}

export interface ObjectFramingSummary {
  id: string;
  in_frustum: boolean;
  screen_bbox: [number, number, number, number] | null;
  clipped_edges: string[];
  clipped_area_pct: number;
  frame_coverage_pct: number;
  visibility_pct: number;
  occluders: OccluderInfo[];
  facing_camera_deg: number;
  distance_to_camera_m: number;
}

export interface FramingWarning {
  code: string;
  severity: string;
  object_id: string;
  message: string;
}

export interface FramingReport {
  timing_ms: number;
  resolution: [number, number];
  ray_grid: [number, number];
  objects: ObjectFramingSummary[];
  warnings: FramingWarning[];
}

export interface ObjectLightingSummary {
  id: string;
  is_static_support: boolean;
  pixel_count: number;
  frame_coverage_pct: number;
  mean_luminance: number;
  mean_ev: number;
  p10_luminance: number;
  p90_luminance: number;
  key_fill_ratio: number;
  crushed_shadow_pct: number;
  clipped_highlight_pct: number;
  contrast_delta_e: number;
}

export interface LightingWarning {
  code: string;
  severity: string;
  object_id: string | null;
  message: string;
}

export interface LightingReport {
  timing_ms: number;
  resolution: [number, number];
  samples: number;
  backend_used: string;
  mean_luminance: number;
  median_luminance: number;
  mean_ev: number;
  p05_ev: number;
  p95_ev: number;
  dynamic_range_stops: number;
  crushed_shadow_pct: number;
  clipped_highlight_pct: number;
  objects: ObjectLightingSummary[];
  warnings: LightingWarning[];
}

export interface ObjectIdLegendEntry {
  index: number;
  id: string;
  color_rgb8: [number, number, number];
  color_hex: string;
}

export interface RenderStillResult {
  output_path: string;
  width: number;
  height: number;
  format: OutputFormat;
  engine_used: RenderEngine;
  backend_used: string;
  gpu_device: string | null;
  tone_mapper: ToneMapper;
  elapsed_ms: number;
  aovs: Record<string, string>;
  manifest_path: string | null;
  object_id_legend: ObjectIdLegendEntry[];
}

export interface RenderVideoResult {
  output_path: string;
  format: VideoFormat;
  width: number;
  height: number;
  fps: number;
  start_frame: number;
  end_frame: number;
  frame_count: number;
  duration_s: number;
  engine_used: RenderEngine;
  backend_used: string;
  gpu_device: string | null;
  aov_dir: string | null;
  aovs: Record<string, string>;
  manifest_path: string | null;
  elapsed_ms: number;
}

export interface PreviewInfo {
  url: string;
  host: string;
  port: number;
}

export interface ValidateResult {
  valid: boolean;
  diagnostics: Diagnostic[];
}

export interface SettledObjectPose {
  id: string;
  position: Vec3;
  rotation_deg: Vec3;
  settled: boolean;
  linear_speed: number;
  angular_speed: number;
}

export interface SettleReport {
  timing_ms: number;
  steps_simulated: number;
  settled_all: boolean;
  objects: SettledObjectPose[];
}

export interface BakePhysicsReport {
  timing_ms: number;
  fps: number;
  frame_count: number;
  tracks: Array<Record<string, unknown>>;
}

export interface TimelineIssueInterval {
  code: string;
  severity: string;
  start_frame: number;
  end_frame: number;
  start_time_s: number;
  end_time_s: number;
  object_ids: string[];
  message: string;
}

export interface TimelineReport {
  timing_ms: number;
  fps: number;
  start_frame: number;
  end_frame: number;
  frame_step: number;
  frames_evaluated: number;
  peak_collision_mm: number;
  min_visibility_pct: number;
  peak_camera_accel: number;
  intervals: TimelineIssueInterval[];
}
