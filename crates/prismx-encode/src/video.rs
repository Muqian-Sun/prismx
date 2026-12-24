use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};

use muxide::api::{Muxer as Mp4Muxer, MuxerBuilder as Mp4MuxerBuilder, VideoCodec as Mp4VideoCodec};
use openh264::encoder::{
    BitRate, Encoder as H264Encoder, EncoderConfig as H264Config, FrameRate, FrameType,
    IntraFramePeriod, VuiConfig,
};
use openh264::formats::{RgbaSliceU8, YUVBuffer};
use openh264::OpenH264API;
use prismx_ir::VideoFormat;
use vp8_encoder::{Encoder as Vp8Encoder, EncoderConfig as Vp8Config, Picture as Vp8Picture};
use webm_muxer::{
    FrameOptions as WebmFrameOptions, Muxer as WebmMuxer, Options as WebmOptions,
    TrackId as WebmTrackId, VideoCodec as WebmVideoCodec, VideoTrack as WebmVideoTrack,
};

use crate::{write_exr, write_png, write_png16, EncodeError};

/// Converts tightly packed RGBA8 pixels into BT.601 studio-range I420 (Y, U, V).
pub fn rgba8_to_i420(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let cw = w / 2;
    let ch = h / 2;
    let y_len = w * h;
    let uv_len = cw * ch;
    let mut i420 = vec![0u8; y_len + 2 * uv_len];
    let (y_plane, uv_planes) = i420.split_at_mut(y_len);
    let (u_plane, v_plane) = uv_planes.split_at_mut(uv_len);

    for py in 0..h {
        let row_off = py * w;
        for px in 0..w {
            let p = (row_off + px) * 4;
            let r = rgba[p] as i32;
            let g = rgba[p + 1] as i32;
            let b = rgba[p + 2] as i32;
            let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            y_plane[row_off + px] = y.clamp(0, 255) as u8;
        }
    }

    for cy in 0..ch {
        let y0 = cy * 2;
        for cx in 0..cw {
            let x0 = cx * 2;
            let mut sum_r = 0i32;
            let mut sum_g = 0i32;
            let mut sum_b = 0i32;
            for dy in 0..2 {
                let row = (y0 + dy) * w;
                for dx in 0..2 {
                    let p = (row + x0 + dx) * 4;
                    sum_r += rgba[p] as i32;
                    sum_g += rgba[p + 1] as i32;
                    sum_b += rgba[p + 2] as i32;
                }
            }
            let r = (sum_r + 2) >> 2;
            let g = (sum_g + 2) >> 2;
            let b = (sum_b + 2) >> 2;
            let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            let c_idx = cy * cw + cx;
            u_plane[c_idx] = u.clamp(0, 255) as u8;
            v_plane[c_idx] = v.clamp(0, 255) as u8;
        }
    }

    i420
}

/// Converts RGBA8 alpha channel into full-range I420 (Y = alpha, U = 128, V = 128) for WebM libvpx alpha.
///
/// FFmpeg/Chromium libvpx alpha decoders copy the secondary VP8 Y plane directly into alpha (`YUVA420P`).
pub fn alpha_to_i420(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let cw = w / 2;
    let ch = h / 2;
    let y_len = w * h;
    let uv_len = cw * ch;
    let mut i420 = vec![128u8; y_len + 2 * uv_len];
    for i in 0..y_len {
        i420[i] = rgba[i * 4 + 3];
    }
    i420
}

// --- Seekable WebM VP8+Alpha EBML Muxer (RFC 8794 / RFC 9559 BlockGroup + BlockAdditions + AlphaMode=1) ---

mod ebml_alpha {
    use super::*;

    const ID_EBML: u32 = 0x1A45_DFA3;
    const ID_EBML_VER: u32 = 0x4286;
    const ID_EBML_READ_VER: u32 = 0x42F7;
    const ID_EBML_MAX_ID_LEN: u32 = 0x42F2;
    const ID_EBML_MAX_SIZE_LEN: u32 = 0x42F3;
    const ID_DOC_TYPE: u32 = 0x4282;
    const ID_DOC_TYPE_VER: u32 = 0x4287;
    const ID_DOC_TYPE_READ_VER: u32 = 0x4285;
    const ID_VOID: u32 = 0xEC;

    const ID_SEGMENT: u32 = 0x1853_8067;
    const ID_SEEK_HEAD: u32 = 0x114D_9B74;
    const ID_SEEK: u32 = 0x4DBB;
    const ID_SEEK_ID: u32 = 0x53AB;
    const ID_SEEK_POS: u32 = 0x53AC;

    const ID_INFO: u32 = 0x1549_A966;
    const ID_TIMESCALE: u32 = 0x2A_D7B1;
    const ID_DURATION: u32 = 0x4489;
    const ID_MUXING_APP: u32 = 0x4D80;
    const ID_WRITING_APP: u32 = 0x5741;

    const ID_TRACKS: u32 = 0x1654_AE6B;
    const ID_TRACK_ENTRY: u32 = 0xAE;
    const ID_TRACK_NUMBER: u32 = 0xD7;
    const ID_TRACK_UID: u32 = 0x73C5;
    const ID_TRACK_TYPE: u32 = 0x83;
    const ID_FLAG_LACING: u32 = 0x9C;
    const ID_CODEC_ID: u32 = 0x86;
    const ID_MAX_BLOCK_ADD_ID: u32 = 0x55EE;
    const ID_VIDEO: u32 = 0xE0;
    const ID_PIXEL_W: u32 = 0xB0;
    const ID_PIXEL_H: u32 = 0xBA;
    const ID_ALPHA_MODE: u32 = 0x53C0;

    const ID_CLUSTER: u32 = 0x1F43_B675;
    const ID_TIMESTAMP: u32 = 0xE7;
    const ID_BLOCK_GROUP: u32 = 0xA0;
    const ID_BLOCK: u32 = 0xA1;
    const ID_BLOCK_DURATION: u32 = 0x9B;
    const ID_REFERENCE_BLOCK: u32 = 0xFB;
    const ID_BLOCK_ADDITIONS: u32 = 0x75A1;
    const ID_BLOCK_MORE: u32 = 0xA6;
    const ID_BLOCK_ADD_ID: u32 = 0xEE;
    const ID_BLOCK_ADDITIONAL: u32 = 0xA5;

    const ID_CUES: u32 = 0x1C53_BB6B;
    const ID_CUE_POINT: u32 = 0xBB;
    const ID_CUE_TIME: u32 = 0xB3;
    const ID_CUE_TRACK_POS: u32 = 0xB7;
    const ID_CUE_TRACK: u32 = 0xF7;
    const ID_CUE_CLUSTER_POS: u32 = 0xF1;
    const ID_CUE_REL_POS: u32 = 0xF0;

    const UNKNOWN_SIZE: [u8; 8] = [0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
    const SEEK_HEAD_SPACE: u64 = 68;
    const DURATION_LEN: u64 = 11;

    fn id_len(id: u32) -> usize {
        if id >= 0x0100_0000 {
            4
        } else if id >= 0x01_0000 {
            3
        } else if id >= 0x0100 {
            2
        } else {
            1
        }
    }

    fn size_len(v: u64) -> usize {
        (1..=8usize).find(|&l| v < (1u64 << (7 * l)) - 1).unwrap_or(8)
    }

    fn push_id(out: &mut Vec<u8>, id: u32) {
        let len = id_len(id);
        out.extend_from_slice(&id.to_be_bytes()[4 - len..]);
    }

    fn push_size_len(out: &mut Vec<u8>, v: u64, len: usize) {
        let marked = v | (1u64 << (7 * len));
        out.extend_from_slice(&marked.to_be_bytes()[8 - len..]);
    }

    fn push_header(out: &mut Vec<u8>, id: u32, size: u64) {
        push_id(out, id);
        push_size_len(out, size, size_len(size));
    }

    fn size8(v: u64) -> [u8; 8] {
        let mut out = [0u8; 8];
        let marked = v | (1u64 << 56);
        out.copy_from_slice(&marked.to_be_bytes());
        out
    }

    #[derive(Default)]
    struct Buf(Vec<u8>);

    impl Buf {
        fn new() -> Self {
            Self(Vec::new())
        }
        fn uint(&mut self, id: u32, val: u64) {
            let bytes = val.to_be_bytes();
            let skip = (val.leading_zeros() / 8).min(7) as usize;
            push_header(&mut self.0, id, (8 - skip) as u64);
            self.0.extend_from_slice(&bytes[skip..]);
        }
        fn uint8(&mut self, id: u32, val: u64) {
            push_header(&mut self.0, id, 8);
            self.0.extend_from_slice(&val.to_be_bytes());
        }
        fn int(&mut self, id: u32, val: i64) {
            let bytes = val.to_be_bytes();
            let mut skip = 0;
            while skip < 7 {
                let (h, n) = (bytes[skip], bytes[skip + 1]);
                if (h == 0x00 && n & 0x80 == 0) || (h == 0xFF && n & 0x80 != 0) {
                    skip += 1;
                } else {
                    break;
                }
            }
            push_header(&mut self.0, id, (8 - skip) as u64);
            self.0.extend_from_slice(&bytes[skip..]);
        }
        fn float(&mut self, id: u32, val: f64) {
            push_header(&mut self.0, id, 8);
            self.0.extend_from_slice(&val.to_bits().to_be_bytes());
        }
        fn binary(&mut self, id: u32, val: &[u8]) {
            push_header(&mut self.0, id, val.len() as u64);
            self.0.extend_from_slice(val);
        }
        fn string(&mut self, id: u32, val: &str) {
            self.binary(id, val.as_bytes());
        }
        fn void(&mut self, total_bytes: u64) {
            let len = total_bytes.saturating_sub(2);
            push_id(&mut self.0, ID_VOID);
            push_size_len(&mut self.0, len, 1);
            self.0.resize(self.0.len() + len as usize, 0);
        }
        fn master(&mut self, id: u32, f: impl FnOnce(&mut Self)) {
            let mut inner = Self::new();
            f(&mut inner);
            push_header(&mut self.0, id, inner.0.len() as u64);
            self.0.extend_from_slice(&inner.0);
        }
    }

    fn seek_head(info_rel: u64, tracks_rel: u64, cues_rel: Option<u64>) -> Vec<u8> {
        let mut entries = vec![(ID_INFO, info_rel), (ID_TRACKS, tracks_rel)];
        if let Some(c) = cues_rel {
            entries.push((ID_CUES, c));
        }
        let mut b = Buf::new();
        b.master(ID_SEEK_HEAD, |b| {
            for (id, rel) in entries {
                b.master(ID_SEEK, |b| {
                    b.binary(ID_SEEK_ID, &id.to_be_bytes());
                    b.uint8(ID_SEEK_POS, rel);
                });
            }
        });
        let rest = SEEK_HEAD_SPACE.saturating_sub(b.0.len() as u64);
        if rest > 0 {
            b.void(rest);
        }
        b.0
    }

    struct ClusterState {
        size_at: u64,
        data_at: u64,
        timestamp_ms: u64,
        blocks: usize,
    }

    struct CuePoint {
        time_ms: u64,
        cluster_rel: u64,
        block_rel: u64,
    }

    pub struct WebmAlphaWriter {
        file: File,
        pos: u64,
        segment_size_at: u64,
        segment_data_at: u64,
        info_rel: u64,
        tracks_rel: u64,
        duration_at: u64,
        cluster: Option<ClusterState>,
        cues: Vec<CuePoint>,
        last_ticks: Option<u64>,
        end_ticks: u64,
    }

    impl WebmAlphaWriter {
        pub fn new(mut file: File, width: u32, height: u32) -> Result<Self, EncodeError> {
            let mut b = Buf::new();
            b.master(ID_EBML, |b| {
                b.uint(ID_EBML_VER, 1);
                b.uint(ID_EBML_READ_VER, 1);
                b.uint(ID_EBML_MAX_ID_LEN, 4);
                b.uint(ID_EBML_MAX_SIZE_LEN, 8);
                b.string(ID_DOC_TYPE, "webm");
                b.uint(ID_DOC_TYPE_VER, 4);
                b.uint(ID_DOC_TYPE_READ_VER, 2);
            });
            push_id(&mut b.0, ID_SEGMENT);
            let segment_size_at = b.0.len() as u64;
            b.0.extend_from_slice(&UNKNOWN_SIZE);
            let segment_data_at = b.0.len() as u64;

            let mut info = Buf::new();
            info.master(ID_INFO, |i| {
                i.uint(ID_TIMESCALE, 1_000_000);
                i.string(ID_MUXING_APP, "prismx 0.1.0");
                i.string(ID_WRITING_APP, "prismx 0.1.0");
                i.void(DURATION_LEN);
            });

            let mut tracks = Buf::new();
            tracks.master(ID_TRACKS, |t| {
                t.master(ID_TRACK_ENTRY, |e| {
                    e.uint(ID_TRACK_NUMBER, 1);
                    e.uint(ID_TRACK_UID, 1);
                    e.uint(ID_TRACK_TYPE, 1);
                    e.uint(ID_FLAG_LACING, 0);
                    e.string(ID_CODEC_ID, "V_VP8");
                    e.uint(ID_MAX_BLOCK_ADD_ID, 1);
                    e.master(ID_VIDEO, |v| {
                        v.uint(ID_PIXEL_W, width as u64);
                        v.uint(ID_PIXEL_H, height as u64);
                        v.uint(ID_ALPHA_MODE, 1);
                    });
                });
            });

            let info_rel = SEEK_HEAD_SPACE;
            let tracks_rel = info_rel + info.0.len() as u64;
            let duration_at = segment_data_at + info_rel + info.0.len() as u64 - DURATION_LEN;
            b.0.extend_from_slice(&seek_head(info_rel, tracks_rel, None));
            b.0.extend_from_slice(&info.0);
            b.0.extend_from_slice(&tracks.0);

            file.write_all(&b.0)?;
            let pos = b.0.len() as u64;
            Ok(Self {
                file,
                pos,
                segment_size_at,
                segment_data_at,
                info_rel,
                tracks_rel,
                duration_at,
                cluster: None,
                cues: Vec::new(),
                last_ticks: None,
                end_ticks: 0,
            })
        }

        fn open_cluster(&mut self, ticks_ms: u64) -> Result<(), EncodeError> {
            let mut b = Vec::with_capacity(24);
            push_id(&mut b, ID_CLUSTER);
            let size_at = self.pos + b.len() as u64;
            b.extend_from_slice(&UNKNOWN_SIZE);
            let data_at = self.pos + b.len() as u64;
            let mut ts = Buf::new();
            ts.uint(ID_TIMESTAMP, ticks_ms);
            b.extend_from_slice(&ts.0);
            self.file.write_all(&b)?;
            self.pos += b.len() as u64;
            self.cluster = Some(ClusterState {
                size_at,
                data_at,
                timestamp_ms: ticks_ms,
                blocks: 0,
            });
            Ok(())
        }

        fn close_cluster(&mut self) -> Result<(), EncodeError> {
            let Some(c) = self.cluster.take() else {
                return Ok(());
            };
            let end = self.pos;
            self.file.seek(SeekFrom::Start(c.size_at))?;
            self.file.write_all(&size8(end - c.data_at))?;
            self.file.seek(SeekFrom::Start(end))?;
            Ok(())
        }

        pub fn write_frame(
            &mut self,
            color_pkt: &[u8],
            alpha_pkt: &[u8],
            timestamp_ns: u64,
            duration_ns: u64,
            keyframe: bool,
        ) -> Result<(), EncodeError> {
            let ticks = timestamp_ns / 1_000_000;
            let dur_ticks = (duration_ns / 1_000_000).max(1);
            let need_new = match &self.cluster {
                None => true,
                Some(c) => c.blocks > 0 && (keyframe || ticks.saturating_sub(c.timestamp_ms) >= 5000),
            };
            if need_new {
                self.close_cluster()?;
                self.open_cluster(ticks)?;
                if keyframe {
                    let c = self.cluster.as_ref().unwrap();
                    self.cues.push(CuePoint {
                        time_ms: ticks,
                        cluster_rel: c.size_at - 4 - self.segment_data_at,
                        block_rel: self.pos - c.data_at,
                    });
                }
            }
            let c_ts = self.cluster.as_ref().unwrap().timestamp_ms;
            let rel = i16::try_from(ticks.saturating_sub(c_ts))
                .map_err(|_| EncodeError::Video("cluster relative timestamp overflow".into()))?;

            let mut additions = Buf::new();
            additions.master(ID_BLOCK_ADDITIONS, |a| {
                a.master(ID_BLOCK_MORE, |m| {
                    m.uint(ID_BLOCK_ADD_ID, 1);
                    m.binary(ID_BLOCK_ADDITIONAL, alpha_pkt);
                });
            });

            let mut blk_hdr = [0u8; 4];
            blk_hdr[0] = 0x81; // track 1 VINT
            let rel_be = rel.to_be_bytes();
            blk_hdr[1] = rel_be[0];
            blk_hdr[2] = rel_be[1];
            blk_hdr[3] = 0x00;

            let mut group_inner = Buf::new();
            let blk_payload = blk_hdr.len() as u64 + color_pkt.len() as u64;
            push_header(&mut group_inner.0, ID_BLOCK, blk_payload);
            group_inner.0.extend_from_slice(&blk_hdr);
            group_inner.0.extend_from_slice(color_pkt);
            group_inner.uint(ID_BLOCK_DURATION, dur_ticks);
            if !keyframe {
                let ref_delta = self
                    .last_ticks
                    .map_or(0, |prev| prev as i64 - ticks as i64);
                group_inner.int(ID_REFERENCE_BLOCK, ref_delta);
            }
            group_inner.0.extend_from_slice(&additions.0);

            let mut outer = Vec::with_capacity(group_inner.0.len() + 16);
            push_header(&mut outer, ID_BLOCK_GROUP, group_inner.0.len() as u64);
            outer.extend_from_slice(&group_inner.0);
            self.file.write_all(&outer)?;
            self.pos += outer.len() as u64;

            if let Some(c) = &mut self.cluster {
                c.blocks += 1;
            }
            self.last_ticks = Some(ticks);
            self.end_ticks = self.end_ticks.max(ticks + dur_ticks);
            Ok(())
        }

        pub fn finish(mut self) -> Result<(), EncodeError> {
            self.close_cluster()?;
            let mut cues_rel = None;
            if !self.cues.is_empty() {
                let mut cb = Buf::new();
                cb.master(ID_CUES, |c| {
                    for cue in &self.cues {
                        c.master(ID_CUE_POINT, |p| {
                            p.uint(ID_CUE_TIME, cue.time_ms);
                            p.master(ID_CUE_TRACK_POS, |tp| {
                                tp.uint(ID_CUE_TRACK, 1);
                                tp.uint(ID_CUE_CLUSTER_POS, cue.cluster_rel);
                                tp.uint(ID_CUE_REL_POS, cue.block_rel);
                            });
                        });
                    }
                });
                cues_rel = Some(self.pos - self.segment_data_at);
                self.file.write_all(&cb.0)?;
                self.pos += cb.0.len() as u64;
            }
            let end = self.pos;

            let mut d = Buf::new();
            d.float(ID_DURATION, self.end_ticks as f64);
            self.file.seek(SeekFrom::Start(self.duration_at))?;
            self.file.write_all(&d.0)?;

            let sh = seek_head(self.info_rel, self.tracks_rel, cues_rel);
            self.file.seek(SeekFrom::Start(self.segment_data_at))?;
            self.file.write_all(&sh)?;

            self.file.seek(SeekFrom::Start(self.segment_size_at))?;
            self.file.write_all(&size8(end - self.segment_data_at))?;
            self.file.seek(SeekFrom::Start(end))?;
            self.file.flush()?;
            Ok(())
        }
    }
}

pub enum VideoStreamWriter {
    Mp4 {
        width: u32,
        height: u32,
        fps: f64,
        gop: u32,
        encoder: H264Encoder,
        muxer: Mp4Muxer<BufWriter<File>>,
        frame_count: u32,
    },
    Webm {
        width: u32,
        height: u32,
        fps: f64,
        gop: u32,
        encoder: Vp8Encoder,
        muxer: WebmMuxer<BufWriter<File>>,
        track: WebmTrackId,
        frame_count: u32,
    },
    WebmAlpha {
        width: u32,
        height: u32,
        fps: f64,
        gop: u32,
        color_encoder: Vp8Encoder,
        alpha_encoder: Vp8Encoder,
        muxer: ebml_alpha::WebmAlphaWriter,
        frame_count: u32,
    },
    Sequence {
        dir: PathBuf,
        format: VideoFormat,
        width: u32,
        height: u32,
    },
    Sidecar {
        child: Child,
        stdin: Option<ChildStdin>,
        format: VideoFormat,
        output_path: PathBuf,
    },
}

fn ensure_parent_dir(path: &Path) -> Result<(), EncodeError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

impl VideoStreamWriter {
    pub fn new(
        format: VideoFormat,
        output_path: impl AsRef<Path>,
        width: u32,
        height: u32,
        fps: f32,
        bitrate_kbps: u32,
        ffmpeg_path: Option<&str>,
    ) -> Result<Self, EncodeError> {
        let out = output_path.as_ref();
        let fps_clamped = fps.clamp(1.0, 240.0);
        let gop = (fps_clamped.round() as u32).max(1);
        let bitrate_bps = bitrate_kbps.clamp(100, 200_000).saturating_mul(1000);

        match format {
            VideoFormat::Mp4 => {
                if width % 2 != 0 || height % 2 != 0 {
                    return Err(EncodeError::Video(format!(
                        "MP4 H.264 requires even dimensions, got {width}x{height}"
                    )));
                }
                ensure_parent_dir(out)?;
                let cfg = H264Config::new()
                    .bitrate(BitRate::from_bps(bitrate_bps))
                    .max_frame_rate(FrameRate::from_hz(fps_clamped))
                    .skip_frames(false)
                    .intra_frame_period(IntraFramePeriod::from_num_frames(gop))
                    .vui(VuiConfig::bt709());
                let encoder = H264Encoder::with_api_config(OpenH264API::from_source(), cfg)
                    .map_err(|e| EncodeError::Video(format!("openh264 init failed: {e}")))?;
                let file = BufWriter::new(File::create(out)?);
                let muxer = Mp4MuxerBuilder::new(file)
                    .video(Mp4VideoCodec::H264, width, height, fps_clamped as f64)
                    .with_fast_start(true)
                    .build()
                    .map_err(|e| EncodeError::Video(format!("MP4 muxer init failed: {e}")))?;
                Ok(Self::Mp4 {
                    width,
                    height,
                    fps: fps_clamped as f64,
                    gop,
                    encoder,
                    muxer,
                    frame_count: 0,
                })
            }
            VideoFormat::Webm => {
                if width % 2 != 0 || height % 2 != 0 {
                    return Err(EncodeError::Video(format!(
                        "WebM VP8 requires even dimensions, got {width}x{height}"
                    )));
                }
                ensure_parent_dir(out)?;
                let mut cfg = Vp8Config::new(width, height, fps_clamped.round() as u32, bitrate_bps);
                cfg.max_bitrate_bps = bitrate_bps.saturating_mul(10).max(50_000_000);
                cfg.keyframe_interval = Some(gop);
                let encoder = Vp8Encoder::new(cfg)
                    .map_err(|e| EncodeError::Video(format!("VP8 init failed: {e}")))?;
                let file = BufWriter::new(File::create(out)?);
                let mut muxer = WebmMuxer::new_seekable(file, WebmOptions::new())
                    .map_err(|e| EncodeError::Video(format!("WebM muxer init failed: {e}")))?;
                let track = muxer
                    .add_video_track(WebmVideoTrack::new(WebmVideoCodec::Vp8, width, height))
                    .map_err(|e| EncodeError::Video(format!("WebM add_video_track failed: {e}")))?;
                Ok(Self::Webm {
                    width,
                    height,
                    fps: fps_clamped as f64,
                    gop,
                    encoder,
                    muxer,
                    track,
                    frame_count: 0,
                })
            }
            VideoFormat::WebmAlpha => {
                if width % 2 != 0 || height % 2 != 0 {
                    return Err(EncodeError::Video(format!(
                        "WebM+Alpha VP8 requires even dimensions, got {width}x{height}"
                    )));
                }
                ensure_parent_dir(out)?;
                let fps_u32 = fps_clamped.round() as u32;
                let mut c_cfg = Vp8Config::new(width, height, fps_u32, bitrate_bps);
                c_cfg.max_bitrate_bps = bitrate_bps.saturating_mul(10).max(50_000_000);
                c_cfg.keyframe_interval = Some(gop);
                let mut a_cfg = Vp8Config::new(width, height, fps_u32, (bitrate_bps / 2).max(200_000));
                a_cfg.max_bitrate_bps = bitrate_bps.saturating_mul(10).max(50_000_000);
                a_cfg.keyframe_interval = Some(gop);

                let color_encoder = Vp8Encoder::new(c_cfg)
                    .map_err(|e| EncodeError::Video(format!("VP8 color encoder init failed: {e}")))?;
                let alpha_encoder = Vp8Encoder::new(a_cfg)
                    .map_err(|e| EncodeError::Video(format!("VP8 alpha encoder init failed: {e}")))?;
                let file = File::create(out)?;
                let muxer = ebml_alpha::WebmAlphaWriter::new(file, width, height)?;
                Ok(Self::WebmAlpha {
                    width,
                    height,
                    fps: fps_clamped as f64,
                    gop,
                    color_encoder,
                    alpha_encoder,
                    muxer,
                    frame_count: 0,
                })
            }
            VideoFormat::PngSequence | VideoFormat::Png16Sequence | VideoFormat::ExrSequence => {
                fs::create_dir_all(out)?;
                Ok(Self::Sequence {
                    dir: out.to_path_buf(),
                    format,
                    width,
                    height,
                })
            }
            VideoFormat::SidecarVp9Alpha
            | VideoFormat::SidecarProres4444
            | VideoFormat::SidecarMp4 => {
                if format.uses_yuv420() && (width % 2 != 0 || height % 2 != 0) {
                    return Err(EncodeError::Video(format!(
                        "{format:?} requires even dimensions, got {width}x{height}"
                    )));
                }
                ensure_parent_dir(out)?;
                let bin = ffmpeg_path
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("ffmpeg");
                let mut cmd = Command::new(bin);
                cmd.args([
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgba",
                    "-video_size",
                    &format!("{width}x{height}"),
                    "-framerate",
                    &format!("{fps_clamped:.6}"),
                    "-i",
                    "pipe:0",
                ]);
                match format {
                    VideoFormat::SidecarVp9Alpha => {
                        cmd.args([
                            "-c:v",
                            "libvpx-vp9",
                            "-pix_fmt",
                            "yuva420p",
                            "-b:v",
                            &format!("{bitrate_kbps}k"),
                            "-auto-alt-ref",
                            "0",
                        ]);
                    }
                    VideoFormat::SidecarProres4444 => {
                        cmd.args([
                            "-c:v",
                            "prores_ks",
                            "-profile:v",
                            "4444",
                            "-pix_fmt",
                            "yuva444p10le",
                        ]);
                    }
                    VideoFormat::SidecarMp4 => {
                        cmd.args([
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-b:v",
                            &format!("{bitrate_kbps}k"),
                            "-movflags",
                            "+faststart",
                        ]);
                    }
                    _ => unreachable!(),
                }
                cmd.arg(out)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped());

                let mut child = cmd.spawn().map_err(|e| {
                    if e.kind() == std::io::ErrorKind::NotFound {
                        EncodeError::SidecarUnavailable(format!(
                            "external FFmpeg sidecar binary '{bin}' not found on PATH; use built-in zero-GPL formats (mp4/webm/webm_alpha/png_sequence/png16_sequence/exr_sequence) or pass a valid ffmpeg_path"
                        ))
                    } else {
                        EncodeError::Video(format!("failed launching sidecar '{bin}': {e}"))
                    }
                })?;
                let stdin = child.stdin.take();
                Ok(Self::Sidecar {
                    child,
                    stdin,
                    format,
                    output_path: out.to_path_buf(),
                })
            }
        }
    }

    pub fn write_frame(
        &mut self,
        sequence_frame_idx: u32,
        rgba8: &[u8],
        rgba16: Option<&[u16]>,
        hdr: Option<&[[f32; 4]]>,
    ) -> Result<(), EncodeError> {
        match self {
            Self::Mp4 {
                width,
                height,
                fps,
                gop,
                encoder,
                muxer,
                frame_count,
            } => {
                let is_kf_req = *frame_count == 0 || (*frame_count % *gop) == 0;
                if is_kf_req {
                    encoder.force_intra_frame();
                }
                let rgb_src = RgbaSliceU8::new(rgba8, (*width as usize, *height as usize));
                let yuv = YUVBuffer::from_rgb_source(rgb_src);
                let bs = encoder
                    .encode(&yuv)
                    .map_err(|e| EncodeError::Video(format!("H264 encode failed: {e}")))?;
                let annex_b = bs.to_vec();
                let is_kf = matches!(bs.frame_type(), FrameType::IDR | FrameType::I) || is_kf_req;
                if annex_b.is_empty() {
                    return Err(EncodeError::Video("openh264 emitted empty frame".into()));
                }
                let pts_s = *frame_count as f64 / *fps;
                muxer
                    .write_video(pts_s, &annex_b, is_kf)
                    .map_err(|e| EncodeError::Video(format!("MP4 mux write failed: {e}")))?;
                *frame_count += 1;
                Ok(())
            }
            Self::Webm {
                width,
                height,
                fps,
                gop,
                encoder,
                muxer,
                track,
                frame_count,
            } => {
                let i420 = rgba8_to_i420(rgba8, *width, *height);
                let pic = Vp8Picture::from_i420(&i420, *width, *height)
                    .ok_or_else(|| EncodeError::Video("failed constructing VP8 I420 picture".into()))?;
                let force_kf = *frame_count == 0 || (*frame_count % *gop) == 0;
                let enc = encoder
                    .encode(&pic, force_kf)
                    .map_err(|e| EncodeError::Video(format!("VP8 encode failed: {e}")))?
                    .ok_or_else(|| EncodeError::Video("VP8 encoder unexpectedly dropped frame".into()))?;
                let ts_ns = ((*frame_count as f64 / *fps) * 1_000_000_000.0).round() as u64;
                let dur_ns = (1_000_000_000.0 / *fps).round().max(1.0) as u64;
                muxer
                    .write_frame_with(
                        *track,
                        &enc.data,
                        ts_ns,
                        WebmFrameOptions::new(enc.keyframe).with_duration(dur_ns),
                    )
                    .map_err(|e| EncodeError::Video(format!("WebM mux write failed: {e}")))?;
                *frame_count += 1;
                Ok(())
            }
            Self::WebmAlpha {
                width,
                height,
                fps,
                gop,
                color_encoder,
                alpha_encoder,
                muxer,
                frame_count,
            } => {
                let c_i420 = rgba8_to_i420(rgba8, *width, *height);
                let a_i420 = alpha_to_i420(rgba8, *width, *height);
                let c_pic = Vp8Picture::from_i420(&c_i420, *width, *height)
                    .ok_or_else(|| EncodeError::Video("failed constructing VP8 color picture".into()))?;
                let a_pic = Vp8Picture::from_i420(&a_i420, *width, *height)
                    .ok_or_else(|| EncodeError::Video("failed constructing VP8 alpha picture".into()))?;
                let force_kf = *frame_count == 0 || (*frame_count % *gop) == 0;
                let c_enc = color_encoder
                    .encode(&c_pic, force_kf)
                    .map_err(|e| EncodeError::Video(format!("VP8 color encode failed: {e}")))?
                    .ok_or_else(|| EncodeError::Video("VP8 color encoder dropped frame".into()))?;
                let a_enc = alpha_encoder
                    .encode(&a_pic, force_kf)
                    .map_err(|e| EncodeError::Video(format!("VP8 alpha encode failed: {e}")))?
                    .ok_or_else(|| EncodeError::Video("VP8 alpha encoder dropped frame".into()))?;
                let ts_ns = ((*frame_count as f64 / *fps) * 1_000_000_000.0).round() as u64;
                let dur_ns = (1_000_000_000.0 / *fps).round().max(1.0) as u64;
                muxer.write_frame(
                    &c_enc.data,
                    &a_enc.data,
                    ts_ns,
                    dur_ns,
                    c_enc.keyframe && a_enc.keyframe,
                )?;
                *frame_count += 1;
                Ok(())
            }
            Self::Sequence {
                dir,
                format,
                width,
                height,
            } => match format {
                VideoFormat::PngSequence => {
                    let path = dir.join(format!("frame_{sequence_frame_idx:04}.png"));
                    write_png(path, *width, *height, rgba8.to_vec())
                }
                VideoFormat::Png16Sequence => {
                    let buf16 = rgba16.ok_or_else(|| {
                        EncodeError::InvalidBuffer("missing 16-bit RGBA buffer for png16_sequence".into())
                    })?;
                    let path = dir.join(format!("frame_{sequence_frame_idx:04}.png"));
                    write_png16(path, *width, *height, buf16.to_vec())
                }
                VideoFormat::ExrSequence => {
                    let fbuf = hdr.ok_or_else(|| {
                        EncodeError::InvalidBuffer("missing HDR buffer for exr_sequence".into())
                    })?;
                    let path = dir.join(format!("frame_{sequence_frame_idx:04}.exr"));
                    write_exr(path, *width, *height, fbuf)
                }
                _ => unreachable!(),
            },
            Self::Sidecar { stdin, .. } => {
                let s = stdin
                    .as_mut()
                    .ok_or_else(|| EncodeError::Video("sidecar stdin already closed".into()))?;
                s.write_all(rgba8)?;
                Ok(())
            }
        }
    }

    pub fn finish(mut self) -> Result<(), EncodeError> {
        match self {
            Self::Mp4 { mut muxer, .. } => {
                muxer
                    .finish_in_place_with_stats()
                    .map_err(|e| EncodeError::Video(format!("MP4 finish failed: {e}")))?;
                muxer.into_writer().flush()?;
                Ok(())
            }
            Self::Webm { muxer, .. } => {
                muxer
                    .finish()
                    .map_err(|e| EncodeError::Video(format!("WebM finish failed: {e}")))?;
                Ok(())
            }
            Self::WebmAlpha { muxer, .. } => muxer.finish(),
            Self::Sequence { .. } => Ok(()),
            Self::Sidecar {
                child,
                ref mut stdin,
                format,
                output_path,
            } => {
                drop(stdin.take());
                let out = child.wait_with_output()?;
                if !out.status.success() {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    return Err(EncodeError::Video(format!(
                        "FFmpeg sidecar ({format:?} -> {}) failed with {:?}: {stderr}",
                        output_path.display(),
                        out.status.code()
                    )));
                }
                Ok(())
            }
        }
    }
}
