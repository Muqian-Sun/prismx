use glam::{Mat3, Vec3};
use prismx_ir::ToneMapper;

#[inline]
pub fn sanitize_rgb(c: [f32; 3]) -> [f32; 3] {
    [
        if c[0].is_finite() { c[0].max(0.0) } else { 0.0 },
        if c[1].is_finite() { c[1].max(0.0) } else { 0.0 },
        if c[2].is_finite() { c[2].max(0.0) } else { 0.0 },
    ]
}

/// Analytical Troy Sobotka AgX view transform (Missing Deadlines polynomial sigmoid fit).
/// Shared identically with shaders/pbr.wgsl so GPU and CPU tracks stay consistent.
pub fn tonemap_agx(color_linear: [f32; 3]) -> [f32; 3] {
    let c = sanitize_rgb(color_linear);
    let agx_inset = Mat3::from_cols(
        Vec3::new(0.84247906, 0.04232824, 0.04237565),
        Vec3::new(0.07843360, 0.87846865, 0.07843360),
        Vec3::new(0.07922375, 0.07916613, 0.87914297),
    );
    let sub = agx_inset * Vec3::from_array(c);

    let min_ev = -12.47393f32;
    let max_ev = 4.02607f32;
    let clamped = sub.max(Vec3::splat(1e-5));
    let x = ((clamped.log2() - min_ev) / (max_ev - min_ev)).clamp(Vec3::ZERO, Vec3::ONE);
    let x2 = x * x;
    let x4 = x2 * x2;
    let processed = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - Vec3::splat(0.00232);

    let agx_outset = Mat3::from_cols(
        Vec3::new(1.1968790, -0.05289685, -0.05297164),
        Vec3::new(-0.09802088, 1.1519031, -0.09804345),
        Vec3::new(-0.09904864, -0.09911685, 1.1973530),
    );
    let out = agx_outset * processed;
    out.clamp(Vec3::ZERO, Vec3::ONE).to_array()
}

/// Narkowicz ACES fitted curve.
pub fn tonemap_aces(color_linear: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = sanitize_rgb(color_linear);
    let f = |v: f32| -> f32 {
        let a = 2.51;
        let b_c = 0.03;
        let c = 2.43;
        let d = 0.59;
        let e = 0.14;
        ((v * (a * v + b_c)) / (v * (c * v + d) + e)).clamp(0.0, 1.0)
    };
    [f(r), f(g), f(b)]
}

#[inline]
pub fn linear_to_srgb_channel(u: f32) -> f32 {
    let v = u.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

pub fn apply_tonemap(color_linear: [f32; 3], mapper: ToneMapper) -> [f32; 3] {
    match mapper {
        ToneMapper::AgX => tonemap_agx(color_linear),
        ToneMapper::Aces => tonemap_aces(color_linear),
        ToneMapper::Linear => {
            let c = sanitize_rgb(color_linear);
            [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]
        }
    }
}

pub fn hdr_to_rgba8(hdr: &[[f32; 4]], mapper: ToneMapper) -> Vec<u8> {
    let mut out = Vec::with_capacity(hdr.len() * 4);
    for px in hdr {
        let mapped = apply_tonemap([px[0], px[1], px[2]], mapper);
        let a = if px[3].is_finite() {
            (px[3].clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            255
        };
        out.push((linear_to_srgb_channel(mapped[0]) * 255.0).round() as u8);
        out.push((linear_to_srgb_channel(mapped[1]) * 255.0).round() as u8);
        out.push((linear_to_srgb_channel(mapped[2]) * 255.0).round() as u8);
        out.push(a);
    }
    out
}

pub fn hdr_to_rgba16(hdr: &[[f32; 4]], mapper: ToneMapper) -> Vec<u16> {
    let mut out = Vec::with_capacity(hdr.len() * 4);
    for px in hdr {
        let mapped = apply_tonemap([px[0], px[1], px[2]], mapper);
        let a = if px[3].is_finite() {
            (px[3].clamp(0.0, 1.0) * 65535.0).round() as u16
        } else {
            65535
        };
        out.push((linear_to_srgb_channel(mapped[0]) * 65535.0).round() as u16);
        out.push((linear_to_srgb_channel(mapped[1]) * 65535.0).round() as u16);
        out.push((linear_to_srgb_channel(mapped[2]) * 65535.0).round() as u16);
        out.push(a);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agx_handles_extreme_hdr_without_nan_and_preserves_monotonic_highlights() {
        let low = tonemap_agx([0.18, 0.18, 0.18]);
        let mid = tonemap_agx([1.0, 1.0, 1.0]);
        let high = tonemap_agx([16.0, 16.0, 16.0]);
        let nan_px = tonemap_agx([f32::NAN, f32::INFINITY, -5.0]);
        assert!(low[0] < mid[0] && mid[0] <= high[0]);
        assert!(high[0] <= 1.0 && high[0] > 0.8);
        assert_eq!(nan_px, tonemap_agx([0.0, 0.0, 0.0]));

        let rgba16 = hdr_to_rgba16(
            &[
                [0.18, 0.18, 0.18, 0.5],
                [8.0, 8.0, 8.0, 1.0],
                [f32::NAN, f32::INFINITY, -1.0, 0.25],
            ],
            ToneMapper::AgX,
        );
        assert_eq!(rgba16.len(), 12);
        assert!(rgba16[0] < rgba16[4], "16-bit AgX must be monotonic");
        assert!(rgba16[4] > 50000);
        assert!((rgba16[3] as i32 - 32768).abs() <= 1);
        assert_eq!(&rgba16[8..11], &[0, 0, 0]);
        assert!((rgba16[11] as i32 - 16384).abs() <= 1);
    }
}
