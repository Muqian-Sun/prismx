use crate::scene::{RenderBackend, RenderEngine, RenderStillOptions, RenderVideoOptions, SceneDocument, UpAxis};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const PROTOCOL_MAGIC: &[u8; 4] = b"PRMX";
pub const PROTOCOL_VERSION: u32 = 1;

fn default_preview_host() -> String {
    "127.0.0.1".to_string()
}

fn default_ray_grid_w() -> u32 {
    160
}

fn default_ray_grid_h() -> u32 {
    90
}

fn default_lighting_samples() -> u32 {
    4
}

fn default_lighting_w() -> u32 {
    160
}

fn default_lighting_h() -> u32 {
    90
}

fn default_settle_duration() -> f32 {
    2.5
}

fn default_substeps() -> u32 {
    120
}

fn default_bake_fps() -> f32 {
    24.0
}

fn default_gravity() -> [f32; 3] {
    [0.0, -9.81, 0.0]
}

fn default_one_u32() -> u32 {
    1
}

fn default_timeline_grid_w() -> u32 {
    128
}

fn default_timeline_grid_h() -> u32 {
    72
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Diagnostic {
    pub path: String,
    pub code: String,
    pub message: String,
}

impl Diagnostic {
    pub fn new(path: impl Into<String>, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            code: code.into(),
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum RuntimeCommand {
    Probe,
    Validate {
        scene: SceneDocument,
    },
    InspectAsset {
        path: String,
        #[serde(default)]
        up_axis: UpAxis,
    },
    InspectSpatial {
        scene: SceneDocument,
    },
    InspectFraming {
        scene: SceneDocument,
        #[serde(default = "default_ray_grid_w")]
        ray_grid_width: u32,
        #[serde(default = "default_ray_grid_h")]
        ray_grid_height: u32,
    },
    InspectLighting {
        scene: SceneDocument,
        #[serde(default = "default_lighting_samples")]
        samples: u32,
        #[serde(default = "default_lighting_w")]
        width: u32,
        #[serde(default = "default_lighting_h")]
        height: u32,
        #[serde(default)]
        backend: RenderBackend,
    },
    SettlePhysics {
        scene: SceneDocument,
        #[serde(default = "default_settle_duration")]
        duration_s: f32,
        #[serde(default = "default_substeps")]
        substeps_per_sec: u32,
        #[serde(default = "default_gravity")]
        gravity: [f32; 3],
    },
    BakePhysics {
        scene: SceneDocument,
        #[serde(default = "default_settle_duration")]
        duration_s: f32,
        #[serde(default = "default_bake_fps")]
        fps: f32,
        #[serde(default = "default_substeps")]
        substeps_per_sec: u32,
        #[serde(default = "default_gravity")]
        gravity: [f32; 3],
    },
    InspectTimeline {
        scene: SceneDocument,
        #[serde(default)]
        start_frame: u32,
        #[serde(default)]
        end_frame: Option<u32>,
        #[serde(default)]
        fps: Option<f32>,
        #[serde(default = "default_one_u32")]
        frame_step: u32,
        #[serde(default = "default_timeline_grid_w")]
        ray_grid_width: u32,
        #[serde(default = "default_timeline_grid_h")]
        ray_grid_height: u32,
    },
    RenderStill {
        scene: SceneDocument,
        options: RenderStillOptions,
    },
    RenderVideo {
        scene: SceneDocument,
        options: RenderVideoOptions,
    },
    StartPreview {
        scene: SceneDocument,
        #[serde(default = "default_preview_host")]
        host: String,
        #[serde(default)]
        port: u16,
        #[serde(default)]
        engine: RenderEngine,
        #[serde(default)]
        backend: RenderBackend,
    },
    StopPreview,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolRequest {
    pub magic: String,
    pub version: u32,
    pub sdk_name: String,
    pub sdk_version: String,
    pub command: RuntimeCommand,
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("missing PRMX magic header")]
    InvalidMagic,
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u32),
    #[error("failed to decode MessagePack request: {0}")]
    Decode(#[from] rmp_serde::decode::Error),
}

pub fn decode_request(raw: &[u8]) -> Result<ProtocolRequest, ProtocolError> {
    if raw.len() < PROTOCOL_MAGIC.len() || &raw[..4] != PROTOCOL_MAGIC {
        return Err(ProtocolError::InvalidMagic);
    }
    let req: ProtocolRequest = rmp_serde::from_slice(&raw[4..])?;
    if req.magic != "PRMX" {
        return Err(ProtocolError::InvalidMagic);
    }
    if req.version != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion(req.version));
    }
    Ok(req)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_protocol_request() {
        let req = ProtocolRequest {
            magic: "PRMX".into(),
            version: PROTOCOL_VERSION,
            sdk_name: "prismx-py".into(),
            sdk_version: "0.1.0".into(),
            command: RuntimeCommand::Probe,
        };
        let mut buf = PROTOCOL_MAGIC.to_vec();
        buf.extend_from_slice(&rmp_serde::to_vec_named(&req).unwrap());
        let decoded = decode_request(&buf).unwrap();
        assert_eq!(decoded.version, 1);

        let req_vid = ProtocolRequest {
            magic: "PRMX".into(),
            version: PROTOCOL_VERSION,
            sdk_name: "prismx-ts".into(),
            sdk_version: "0.1.0".into(),
            command: RuntimeCommand::RenderVideo {
                scene: SceneDocument::default(),
                options: RenderVideoOptions::default(),
            },
        };
        let mut vbuf = PROTOCOL_MAGIC.to_vec();
        vbuf.extend_from_slice(&rmp_serde::to_vec_named(&req_vid).unwrap());
        let dec_vid = decode_request(&vbuf).unwrap();
        assert!(matches!(dec_vid.command, RuntimeCommand::RenderVideo { .. }));

        let req_prev = ProtocolRequest {
            magic: "PRMX".into(),
            version: PROTOCOL_VERSION,
            sdk_name: "prismx-py".into(),
            sdk_version: "0.1.0".into(),
            command: RuntimeCommand::StartPreview {
                scene: SceneDocument::default(),
                host: "127.0.0.1".into(),
                port: 0,
                engine: RenderEngine::Raster,
                backend: RenderBackend::Auto,
            },
        };
        let mut pbuf = PROTOCOL_MAGIC.to_vec();
        pbuf.extend_from_slice(&rmp_serde::to_vec_named(&req_prev).unwrap());
        assert!(matches!(decode_request(&pbuf).unwrap().command, RuntimeCommand::StartPreview { .. }));
    }

    #[test]
    fn rejects_wrong_magic_or_version() {
        assert!(matches!(decode_request(b"BAD!"), Err(ProtocolError::InvalidMagic)));
        let req = ProtocolRequest {
            magic: "PRMX".into(),
            version: 99,
            sdk_name: "test".into(),
            sdk_version: "0.1.0".into(),
            command: RuntimeCommand::Probe,
        };
        let mut buf = PROTOCOL_MAGIC.to_vec();
        buf.extend_from_slice(&rmp_serde::to_vec_named(&req).unwrap());
        assert!(matches!(decode_request(&buf), Err(ProtocolError::UnsupportedVersion(99))));
    }
}
