use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::EncodeError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestObjectIdEntry {
    pub index: u32,
    pub id: String,
    pub color_rgb8: [u8; 3],
    pub color_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestCameraFrame {
    pub frame: u32,
    pub time_s: f32,
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_y_deg: f32,
    pub focal_length_mm: Option<f32>,
    pub f_stop: Option<f32>,
    pub focus_distance_m: Option<f32>,
    pub near: f32,
    pub far: f32,
    pub view_proj_col_major: [[f32; 4]; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestAovEntry {
    pub pass: String,
    pub format: String,
    pub path: String,
    pub color_encoding: String,
    pub depth_range_m: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FramexLayerSuggestion {
    pub role: String,
    pub kind: String,
    pub path: String,
    pub blend_mode: String,
    pub alpha_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FramexManifest {
    pub schema_version: String,
    pub generator: String,
    pub scene_id: String,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub frame_count: u32,
    pub duration_s: f32,
    pub tone_mapper: String,
    pub color_space: String,
    pub alpha_mode: String,
    pub primary_output: String,
    pub depth_range_m: [f32; 2],
    pub aovs: BTreeMap<String, ManifestAovEntry>,
    pub object_id_legend: Vec<ManifestObjectIdEntry>,
    pub camera_frames: Vec<ManifestCameraFrame>,
    pub framex_layers: Vec<FramexLayerSuggestion>,
}

pub fn write_framex_manifest(
    path: impl AsRef<Path>,
    manifest: &FramexManifest,
) -> Result<(), EncodeError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|e| EncodeError::Video(format!("failed serializing framex_manifest.json: {e}")))?;
    fs::write(path, json)?;
    Ok(())
}
