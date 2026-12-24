pub mod manifest;
pub mod video;

pub use manifest::{
    write_framex_manifest, FramexLayerSuggestion, FramexManifest, ManifestAovEntry,
    ManifestCameraFrame, ManifestObjectIdEntry,
};
pub use video::{alpha_to_i420, rgba8_to_i420, VideoStreamWriter};

use image::{DynamicImage, ImageBuffer, ImageFormat, Rgba, RgbaImage};
use std::fs;
use std::io::Cursor;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum EncodeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image encoding error: {0}")]
    Image(#[from] image::ImageError),
    #[error("EXR encoding error: {0}")]
    Exr(#[from] exr::error::Error),
    #[error("invalid buffer size: {0}")]
    InvalidBuffer(String),
    #[error("video encoding error: {0}")]
    Video(String),
    #[error("external sidecar unavailable: {0}")]
    SidecarUnavailable(String),
}

pub fn write_png(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba_u8: Vec<u8>,
) -> Result<(), EncodeError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba_u8.len() != expected {
        return Err(EncodeError::InvalidBuffer(format!(
            "PNG buffer length {} != expected {}",
            rgba_u8.len(),
            expected
        )));
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let img = RgbaImage::from_raw(width, height, rgba_u8)
        .ok_or_else(|| EncodeError::InvalidBuffer("failed to construct RgbaImage".into()))?;
    img.save_with_format(path, ImageFormat::Png)?;
    Ok(())
}

pub fn write_png16(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba_u16: Vec<u16>,
) -> Result<(), EncodeError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba_u16.len() != expected {
        return Err(EncodeError::InvalidBuffer(format!(
            "PNG16 buffer length {} != expected {}",
            rgba_u16.len(),
            expected
        )));
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let img = ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width, height, rgba_u16)
        .ok_or_else(|| EncodeError::InvalidBuffer("failed to construct Rgba<u16> image".into()))?;
    DynamicImage::ImageRgba16(img).save_with_format(path, ImageFormat::Png)?;
    Ok(())
}

pub fn encode_png_bytes(width: u32, height: u32, rgba_u8: Vec<u8>) -> Result<Vec<u8>, EncodeError> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba_u8.len() != expected {
        return Err(EncodeError::InvalidBuffer(format!(
            "PNG buffer length {} != expected {}",
            rgba_u8.len(),
            expected
        )));
    }
    let img = RgbaImage::from_raw(width, height, rgba_u8)
        .ok_or_else(|| EncodeError::InvalidBuffer("failed to construct RgbaImage".into()))?;
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::Png)?;
    Ok(cursor.into_inner())
}

pub fn write_exr(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    rgba_f32: &[[f32; 4]],
) -> Result<(), EncodeError> {
    let expected = (width as usize) * (height as usize);
    if rgba_f32.len() != expected {
        return Err(EncodeError::InvalidBuffer(format!(
            "EXR buffer length {} != expected {}",
            rgba_f32.len(),
            expected
        )));
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let w = width as usize;
    exr::prelude::write_rgba_file(path, w, height as usize, |x, y| {
        let px = rgba_f32[y * w + x];
        (
            if px[0].is_finite() { px[0] } else { 0.0 },
            if px[1].is_finite() { px[1] } else { 0.0 },
            if px[2].is_finite() { px[2] } else { 0.0 },
            if px[3].is_finite() { px[3].clamp(0.0, 1.0) } else { 1.0 },
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_roundtrips_hdr_exr_and_png() {
        let dir = tempfile::tempdir().unwrap();
        let png_path = dir.path().join("out.png");
        let exr_path = dir.path().join("out.exr");

        let rgba8 = vec![255, 128, 0, 255, 0, 255, 64, 255, 10, 20, 30, 255, 255, 255, 255, 255];
        write_png(&png_path, 2, 2, rgba8).unwrap();
        assert!(png_path.is_file());
        let decoded = image::open(&png_path).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        assert_eq!(decoded.get_pixel(0, 0).0, [255, 128, 0, 255]);

        let hdr = vec![
            [4.5, 1.25, 0.25, 1.0],
            [0.1, 2.75, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0, 1.0],
        ];
        write_exr(&exr_path, 2, 2, &hdr).unwrap();
        assert!(exr_path.is_file());

        struct Grid(Vec<[f32; 4]>);
        let layer = exr::prelude::read_first_rgba_layer_from_file(
            &exr_path,
            |res, _| Grid(vec![[0.0; 4]; res.x() * res.y()]),
            |g, pos, (r, gch, b, a): (f32, f32, f32, f32)| {
                g.0[pos.y() * 2 + pos.x()] = [r, gch, b, a];
            },
        )
        .unwrap();
        let px0 = layer.layer_data.channel_data.pixels.0[0];
        assert!((px0[0] - 4.5).abs() < 1e-4, "expected linear HDR 4.5, got {:?}", px0);
        assert!((layer.layer_data.channel_data.pixels.0[1][1] - 2.75).abs() < 1e-4);

        // 16-bit PNG roundtrip + in-memory PNG bytes
        let png16_path = dir.path().join("out16.png");
        let rgba16 = vec![
            65535, 32768, 1024, 50000, 100, 200, 300, 65535, 0, 0, 0, 0, 40000, 50000, 60000, 65535,
        ];
        write_png16(&png16_path, 2, 2, rgba16).unwrap();
        let dec16 = image::open(&png16_path).unwrap().to_rgba16();
        assert_eq!(dec16.get_pixel(0, 0).0, [65535, 32768, 1024, 50000]);
        assert_eq!(dec16.get_pixel(0, 1).0, [0, 0, 0, 0]);

        let mem_png = encode_png_bytes(1, 1, vec![12, 34, 56, 255]).unwrap();
        assert_eq!(&mem_png[..4], b"\x89PNG");
    }

    fn make_synthetic_rgba(w: u32, h: u32, frame: u32) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let inside = x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4;
                if inside {
                    buf[p] = ((x * 3 + frame * 30) & 255) as u8;
                    buf[p + 1] = ((y * 4 + frame * 15) & 255) as u8;
                    buf[p + 2] = 220;
                    buf[p + 3] = 255;
                } else {
                    buf[p] = 0;
                    buf[p + 1] = 0;
                    buf[p + 2] = 0;
                    buf[p + 3] = 0;
                }
            }
        }
        buf
    }

    #[test]
    fn encodes_builtin_mp4_webm_webm_alpha_and_rejects_missing_sidecar() {
        use prismx_ir::VideoFormat;
        use std::process::Command;

        let dir = tempfile::tempdir().unwrap();
        let w = 64u32;
        let h = 64u32;

        // 1. Built-in Zero-GPL H.264 MP4 (openh264 + muxide)
        let mp4_path = dir.path().join("test.mp4");
        let mut mp4 = VideoStreamWriter::new(VideoFormat::Mp4, &mp4_path, w, h, 24.0, 1500, None).unwrap();
        for f in 0..6 {
            mp4.write_frame(f, &make_synthetic_rgba(w, h, f), None, None).unwrap();
        }
        mp4.finish().unwrap();
        let mp4_bytes = fs::read(&mp4_path).unwrap();
        assert!(mp4_bytes.len() > 500);
        assert!(mp4_bytes.windows(4).any(|s| s == b"ftyp"));
        assert!(mp4_bytes.windows(4).any(|s| s == b"moov"));

        // 2. Built-in Zero-GPL VP8 WebM (vp8-encoder + webm-muxer)
        let webm_path = dir.path().join("test.webm");
        let mut webm = VideoStreamWriter::new(VideoFormat::Webm, &webm_path, w, h, 24.0, 1500, None).unwrap();
        for f in 0..6 {
            webm.write_frame(f, &make_synthetic_rgba(w, h, f), None, None).unwrap();
        }
        webm.finish().unwrap();
        let webm_bytes = fs::read(&webm_path).unwrap();
        assert!(webm_bytes.len() > 300);
        assert_eq!(&webm_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);

        // 3. Built-in Zero-GPL VP8+Alpha WebM (AlphaMode=1 + BlockAdditions)
        let alpha_path = dir.path().join("test_alpha.webm");
        let mut webma =
            VideoStreamWriter::new(VideoFormat::WebmAlpha, &alpha_path, w, h, 24.0, 1500, None).unwrap();
        for f in 0..6 {
            webma.write_frame(f, &make_synthetic_rgba(w, h, f), None, None).unwrap();
        }
        webma.finish().unwrap();
        let alpha_bytes = fs::read(&alpha_path).unwrap();
        assert_eq!(&alpha_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
        // AlphaMode=1 EBML element [0x53, 0xC0, 0x81, 0x01] and BlockAdditions [0x75, 0xA1]
        assert!(alpha_bytes.windows(4).any(|s| s == [0x53, 0xC0, 0x81, 0x01]));
        assert!(alpha_bytes.windows(2).any(|s| s == [0x75, 0xA1]));

        // Host FFmpeg empirical verification if installed on this machine
        if let Ok(ffp) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,nb_read_frames",
                "-of",
                "json",
            ])
            .arg(&mp4_path)
            .output()
        {
            if ffp.status.success() {
                let s = String::from_utf8_lossy(&ffp.stdout);
                assert!(s.contains("\"codec_name\": \"h264\""), "ffprobe mp4: {s}");
                assert!(s.contains("\"nb_read_frames\": \"6\""), "ffprobe mp4 frames: {s}");
            }
        }
        if let Ok(ffp) = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,nb_read_frames",
                "-of",
                "json",
            ])
            .arg(&webm_path)
            .output()
        {
            if ffp.status.success() {
                let s = String::from_utf8_lossy(&ffp.stdout);
                assert!(s.contains("\"codec_name\": \"vp8\""), "ffprobe webm: {s}");
                assert!(s.contains("\"nb_read_frames\": \"6\""), "ffprobe webm frames: {s}");
            }
        }
        if let Ok(dec) = Command::new("ffmpeg")
            .args(["-v", "error", "-c:v", "libvpx", "-i"])
            .arg(&alpha_path)
            .args(["-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"])
            .output()
        {
            assert!(
                dec.status.success() && dec.stdout.len() >= (w * h * 4) as usize,
                "ffmpeg libvpx decode failed: {}",
                String::from_utf8_lossy(&dec.stderr)
            );
            let raw = &dec.stdout;
            let corner_a = raw[3];
            let center_p = ((h / 2) * w + (w / 2)) as usize * 4 + 3;
            let center_a = raw[center_p];
            assert!(corner_a < 10, "decoded WebM+Alpha corner alpha was {corner_a}, expected < 10");
            assert!(center_a > 245, "decoded WebM+Alpha center alpha was {center_a}, expected > 245");
        }

        // 4. Negative check: missing sidecar binary surfaces SidecarUnavailable
        let bad_sidecar = VideoStreamWriter::new(
            VideoFormat::SidecarVp9Alpha,
            dir.path().join("nope.webm"),
            w,
            h,
            24.0,
            1500,
            Some("/nonexistent/prismx-ffmpeg-missing"),
        );
        assert!(matches!(bad_sidecar, Err(EncodeError::SidecarUnavailable(_))));
    }
}
