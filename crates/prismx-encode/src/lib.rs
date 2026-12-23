use image::{ImageFormat, RgbaImage};
use std::fs;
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
    }
}
