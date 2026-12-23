use crate::primitives::TriangleMesh;
use crate::GeomError;
use glam::{Quat, Vec2, Vec3};
use std::path::Path;
use ttf_parser::{Face, OutlineBuilder};

fn signed_area_2d(poly: &[[f32; 2]]) -> f32 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn ensure_ccw_2d(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut out = pts.to_vec();
    if signed_area_2d(&out) < 0.0 {
        out.reverse();
    }
    out
}

fn ensure_cw_2d(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut out = pts.to_vec();
    if signed_area_2d(&out) > 0.0 {
        out.reverse();
    }
    out
}

fn point_in_poly_2d(pt: [f32; 2], poly: &[[f32; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let intersect = ((pi[1] > pt[1]) != (pj[1] > pt[1]))
            && (pt[0] < (pj[0] - pi[0]) * (pt[1] - pi[1]) / ((pj[1] - pi[1]) + 1e-12) + pi[0]);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn compute_miter_inset(ring_ccw: &[[f32; 2]], inset: f32) -> Vec<[f32; 2]> {
    let n = ring_ccw.len();
    if n < 3 || inset <= 1e-6 {
        return ring_ccw.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = Vec2::from_array(ring_ccw[(i + n - 1) % n]);
        let curr = Vec2::from_array(ring_ccw[i]);
        let next = Vec2::from_array(ring_ccw[(i + 1) % n]);
        let e0 = (curr - prev).normalize_or_zero();
        let e1 = (next - curr).normalize_or_zero();
        // Inward normal of CCW edge e=(dx, dy) is (-dy, dx)
        let n0 = Vec2::new(-e0.y, e0.x);
        let n1 = Vec2::new(-e1.y, e1.x);
        let bis = (n0 + n1).normalize_or_zero();
        let cos_h = bis.dot(n0).abs().max(0.35);
        let step = (inset / cos_h).min(inset * 2.5);
        let p = curr + bis * step;
        out.push([p.x, p.y]);
    }
    out
}

pub fn build_extrude(
    profile: &[[f32; 2]],
    holes: &[Vec<[f32; 2]>],
    depth: f32,
    bevel_size: f32,
    _bevel_segments: u32,
) -> Result<TriangleMesh, GeomError> {
    if profile.len() < 3 || depth <= 0.0 {
        return Err(GeomError::InvalidAsset(
            "extrude requires profile >= 3 points and positive depth".into(),
        ));
    }

    let outer = ensure_ccw_2d(profile);
    let clean_holes: Vec<Vec<[f32; 2]>> = holes
        .iter()
        .filter(|h| h.len() >= 3 && signed_area_2d(h).abs() > 1e-10)
        .map(|h| ensure_cw_2d(h))
        .collect();

    let mut min_edge = f32::INFINITY;
    for i in 0..outer.len() {
        let a = Vec2::from_array(outer[i]);
        let b = Vec2::from_array(outer[(i + 1) % outer.len()]);
        min_edge = min_edge.min((b - a).length());
    }
    let bevel = bevel_size.max(0.0).min(0.35 * depth).min(0.25 * min_edge);

    // Triangulate 2D profile + holes once via earcutr (uses flat outer/holes)
    let mut flat_coords: Vec<f64> = Vec::new();
    let mut all_rings_2d: Vec<Vec<[f32; 2]>> = Vec::with_capacity(1 + clean_holes.len());
    for &p in &outer {
        flat_coords.push(p[0] as f64);
        flat_coords.push(p[1] as f64);
    }
    all_rings_2d.push(outer.clone());

    let mut hole_indices = Vec::with_capacity(clean_holes.len());
    for h in &clean_holes {
        hole_indices.push(flat_coords.len() / 2);
        for &p in h {
            flat_coords.push(p[0] as f64);
            flat_coords.push(p[1] as f64);
        }
        all_rings_2d.push(h.clone());
    }

    let tri_indices = earcutr::earcut(&flat_coords, &hole_indices, 2).map_err(|e| {
        GeomError::InvalidAsset(format!("2D triangulation failed for extrude: {e}"))
    })?;
    if tri_indices.len() < 3 {
        return Err(GeomError::InvalidAsset(
            "extrude triangulation produced zero triangles".into(),
        ));
    }

    let hz = depth * 0.5;
    let body_hz = (hz - bevel).max(1e-5);

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Inset cap vertices if bevel > 0
    let mut cap_points_2d: Vec<[f32; 2]> = Vec::new();
    if bevel > 1e-5 {
        cap_points_2d.extend_from_slice(&compute_miter_inset(&outer, bevel));
        for h in &clean_holes {
            // For CW hole, inward into hole means negative inset relative to solid
            cap_points_2d.extend_from_slice(&compute_miter_inset(h, -bevel));
        }
    } else {
        cap_points_2d.extend_from_slice(&outer);
        for h in &clean_holes {
            cap_points_2d.extend_from_slice(h);
        }
    }

    // Front (+Z) cap
    let front_base = positions.len() as u32;
    for &xy in &cap_points_2d {
        positions.push([xy[0], xy[1], hz]);
        normals.push([0.0, 0.0, 1.0]);
        uvs.push([xy[0], xy[1]]);
    }
    for tri in tri_indices.chunks_exact(3) {
        let i0 = front_base + tri[0] as u32;
        let i1 = front_base + tri[1] as u32;
        let i2 = front_base + tri[2] as u32;
        let p0 = Vec3::from_array(positions[i0 as usize]);
        let p1 = Vec3::from_array(positions[i1 as usize]);
        let p2 = Vec3::from_array(positions[i2 as usize]);
        if (p1 - p0).cross(p2 - p0).z >= 0.0 {
            indices.push([i0, i1, i2]);
        } else {
            indices.push([i0, i2, i1]);
        }
    }

    // Back (-Z) cap
    let back_base = positions.len() as u32;
    for &xy in &cap_points_2d {
        positions.push([xy[0], xy[1], -hz]);
        normals.push([0.0, 0.0, -1.0]);
        uvs.push([xy[0], xy[1]]);
    }
    for tri in tri_indices.chunks_exact(3) {
        let i0 = back_base + tri[0] as u32;
        let i1 = back_base + tri[1] as u32;
        let i2 = back_base + tri[2] as u32;
        let p0 = Vec3::from_array(positions[i0 as usize]);
        let p1 = Vec3::from_array(positions[i1 as usize]);
        let p2 = Vec3::from_array(positions[i2 as usize]);
        if (p1 - p0).cross(p2 - p0).z <= 0.0 {
            indices.push([i0, i1, i2]);
        } else {
            indices.push([i0, i2, i1]);
        }
    }

    // Side walls + optional front/back bevel chamfers along outer + hole rings
    let mut ring_offset = 0usize;
    for ring in &all_rings_2d {
        let n = ring.len();
        let cap_ring = &cap_points_2d[ring_offset..ring_offset + n];
        ring_offset += n;

        let mut add_quad_band = |a0: [f32; 3], b0: [f32; 3], b1: [f32; 3], a1: [f32; 3]| {
            let va0 = Vec3::from_array(a0);
            let vb0 = Vec3::from_array(b0);
            let va1 = Vec3::from_array(a1);
            let nrm = (vb0 - va0).cross(va1 - va0).normalize_or_zero().to_array();
            let base = positions.len() as u32;
            positions.extend_from_slice(&[a0, b0, b1, a1]);
            normals.extend_from_slice(&[nrm; 4]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.push([base, base + 1, base + 2]);
            indices.push([base, base + 2, base + 3]);
        };

        for i in 0..n {
            let j = (i + 1) % n;
            let p0 = ring[i];
            let p1 = ring[j];
            let c0 = cap_ring[i];
            let c1 = cap_ring[j];

            if bevel > 1e-5 {
                // Back bevel: cap(-hz) -> body(-body_hz)
                add_quad_band(
                    [c0[0], c0[1], -hz],
                    [c1[0], c1[1], -hz],
                    [p1[0], p1[1], -body_hz],
                    [p0[0], p0[1], -body_hz],
                );
                // Main body side wall
                add_quad_band(
                    [p0[0], p0[1], -body_hz],
                    [p1[0], p1[1], -body_hz],
                    [p1[0], p1[1], body_hz],
                    [p0[0], p0[1], body_hz],
                );
                // Front bevel: body(+body_hz) -> cap(+hz)
                add_quad_band(
                    [p0[0], p0[1], body_hz],
                    [p1[0], p1[1], body_hz],
                    [c1[0], c1[1], hz],
                    [c0[0], c0[1], hz],
                );
            } else {
                add_quad_band(
                    [p0[0], p0[1], -hz],
                    [p1[0], p1[1], -hz],
                    [p1[0], p1[1], hz],
                    [p0[0], p0[1], hz],
                );
            }
        }
    }

    Ok(TriangleMesh::from_raw(positions, normals, uvs, indices))
}

pub fn build_bevel_box(size: [f32; 3], bevel_radius: f32, bevel_segments: u32) -> TriangleMesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let min_half = hx.min(hy).min(hz);
    let r = bevel_radius.max(0.0).min(min_half * 0.99);
    if r <= 1e-5 {
        return crate::primitives::build_primitive_mesh(&prismx_ir::GeometrySpec::Box { size }).unwrap();
    }

    let ix = (hx - r).max(0.0);
    let iy = (hy - r).max(0.0);
    let iz = (hz - r).max(0.0);
    let segs = bevel_segments.clamp(1, 16) as usize;

    // 1D grid across [-half, -inner] (segs intervals), [-inner, +inner] (1), [+inner, +half] (segs)
    fn axis_grid(half: f32, inner: f32, segs: usize) -> Vec<f32> {
        let mut pts = Vec::with_capacity(2 * segs + 2);
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            pts.push(-half + t * (half - inner));
        }
        let start = if inner > 1e-6 { 0 } else { 1 };
        for k in start..=segs {
            let t = k as f32 / segs as f32;
            pts.push(inner + t * (half - inner));
        }
        pts
    }

    let gx = axis_grid(hx, ix, segs);
    let gy = axis_grid(hy, iy, segs);
    let gz = axis_grid(hz, iz, segs);

    let project_bevel = |raw: Vec3| -> ([f32; 3], [f32; 3]) {
        let clamped = Vec3::new(
            raw.x.clamp(-ix, ix),
            raw.y.clamp(-iy, iy),
            raw.z.clamp(-iz, iz),
        );
        let d = raw - clamped;
        let len = d.length();
        if len > 1e-6 {
            let n = d / len;
            ((clamped + n * r).to_array(), n.to_array())
        } else {
            let ax = (hx - raw.x.abs()).min(hy - raw.y.abs()).min(hz - raw.z.abs());
            let n = if (hx - raw.x.abs() - ax).abs() < 1e-5 {
                [raw.x.signum(), 0.0, 0.0]
            } else if (hy - raw.y.abs() - ax).abs() < 1e-5 {
                [0.0, raw.y.signum(), 0.0]
            } else {
                [0.0, 0.0, raw.z.signum()]
            };
            (raw.to_array(), n)
        }
    };

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Emit 6 subdivided faces mapped onto the Minkowski rounded core
    let mut add_face = |u_vals: &[f32], v_vals: &[f32], map_pt: &dyn Fn(f32, f32) -> Vec3, flip: bool| {
        let nu = u_vals.len();
        let nv = v_vals.len();
        let base = positions.len() as u32;
        for (iv, &v) in v_vals.iter().enumerate() {
            for (iu, &u) in u_vals.iter().enumerate() {
                let raw = map_pt(u, v);
                let (p, n) = project_bevel(raw);
                positions.push(p);
                normals.push(n);
                uvs.push([iu as f32 / (nu - 1) as f32, iv as f32 / (nv - 1) as f32]);
            }
        }
        let stride = nu as u32;
        for iv in 0..(nv - 1) as u32 {
            for iu in 0..(nu - 1) as u32 {
                let a = base + iv * stride + iu;
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                if flip {
                    indices.push([a, c, b]);
                    indices.push([a, d, c]);
                } else {
                    indices.push([a, b, c]);
                    indices.push([a, c, d]);
                }
            }
        }
    };

    add_face(&gx, &gy, &|x, y| Vec3::new(x, y, hz), false); // +Z
    add_face(&gx, &gy, &|x, y| Vec3::new(x, y, -hz), true); // -Z
    add_face(&gz, &gy, &|z, y| Vec3::new(hx, y, z), true); // +X
    add_face(&gz, &gy, &|z, y| Vec3::new(-hx, y, z), false); // -X
    add_face(&gx, &gz, &|x, z| Vec3::new(x, hy, z), true); // +Y
    add_face(&gx, &gz, &|x, z| Vec3::new(x, -hy, z), false); // -Y

    TriangleMesh::from_raw(positions, normals, uvs, indices)
}

pub fn build_lathe(
    profile: &[[f32; 2]],
    segments: u32,
    phi_start_deg: f32,
    phi_length_deg: f32,
) -> Result<TriangleMesh, GeomError> {
    if profile.len() < 2 {
        return Err(GeomError::InvalidAsset("lathe requires >= 2 profile points".into()));
    }
    let segs = segments.max(3) as usize;
    let m = profile.len();
    let full_turn = (phi_length_deg - 360.0).abs() < 1e-2;
    let phi_start = phi_start_deg.to_radians();
    let phi_len = phi_length_deg.clamp(1.0, 360.0).to_radians();

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    // Determine profile winding sense to guarantee outward normals
    let mut net_dy = 0.0f32;
    for j in 0..(m - 1) {
        net_dy += profile[j + 1][1] - profile[j][1];
    }
    let prof_pts: Vec<[f32; 2]> = if net_dy >= 0.0 {
        profile.to_vec()
    } else {
        let mut rev = profile.to_vec();
        rev.reverse();
        rev
    };

    // Build profile tangent normals in 2D (r, y)
    let mut prof_nrm = vec![[1.0f32, 0.0f32]; m];
    for j in 0..m {
        let p_prev = prof_pts[j.saturating_sub(1)];
        let p_next = prof_pts[(j + 1).min(m - 1)];
        let dr = p_next[0] - p_prev[0];
        let dy = p_next[1] - p_prev[1];
        // Profile advances upwards (+y) along outside of solid -> outward 2D normal is (dy, -dr)
        let n = Vec2::new(dy, -dr).normalize_or_zero();
        prof_nrm[j] = if n.length_squared() > 1e-6 {
            [n.x, n.y]
        } else {
            [1.0, 0.0]
        };
    }

    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let phi = phi_start + u * phi_len;
        let cos_p = phi.cos();
        let sin_p = phi.sin();
        for (j, &[r, y]) in prof_pts.iter().enumerate() {
            let rad = r.max(0.0);
            let x = rad * cos_p;
            let z = -rad * sin_p;
            let nr = prof_nrm[j][0];
            let ny = prof_nrm[j][1];
            positions.push([x, y, z]);
            normals.push([nr * cos_p, ny, -nr * sin_p]);
            uvs.push([u, j as f32 / (m - 1) as f32]);
        }
    }

    let stride = m as u32;
    for i in 0..segs as u32 {
        for j in 0..(m - 1) as u32 {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = b + 1;
            let d = a + 1;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }

    // Cap bottom & top if end radius > 0 (so closed Lathe shapes like vases/cups are solid)
    if full_turn {
        let r0 = prof_pts[0][0];
        let y0 = prof_pts[0][1];
        if r0 > 1e-5 {
            let c_idx = positions.len() as u32;
            positions.push([0.0, y0, 0.0]);
            normals.push([0.0, -1.0, 0.0]);
            uvs.push([0.5, 0.5]);
            let base = positions.len() as u32;
            for i in 0..segs {
                let phi = phi_start + (i as f32 / segs as f32) * phi_len;
                positions.push([r0 * phi.cos(), y0, -r0 * phi.sin()]);
                normals.push([0.0, -1.0, 0.0]);
                uvs.push([0.5 + 0.5 * phi.cos(), 0.5 - 0.5 * phi.sin()]);
            }
            for i in 0..segs as u32 {
                let i1 = base + i;
                let i2 = base + (i + 1) % segs as u32;
                indices.push([c_idx, i2, i1]);
            }
        }
        let r1 = prof_pts[m - 1][0];
        let y1 = prof_pts[m - 1][1];
        if r1 > 1e-5 {
            let c_idx = positions.len() as u32;
            positions.push([0.0, y1, 0.0]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([0.5, 0.5]);
            let base = positions.len() as u32;
            for i in 0..segs {
                let phi = phi_start + (i as f32 / segs as f32) * phi_len;
                positions.push([r1 * phi.cos(), y1, -r1 * phi.sin()]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([0.5 + 0.5 * phi.cos(), 0.5 + 0.5 * phi.sin()]);
            }
            for i in 0..segs as u32 {
                let i1 = base + i;
                let i2 = base + (i + 1) % segs as u32;
                indices.push([c_idx, i1, i2]);
            }
        }
    }

    Ok(TriangleMesh::from_raw(positions, normals, uvs, indices))
}

pub fn build_sweep(
    profile: &[[f32; 2]],
    path: &[[f32; 3]],
    closed_path: bool,
    scale_end: f32,
    twist_deg: f32,
) -> Result<TriangleMesh, GeomError> {
    if profile.len() < 3 || path.len() < 2 {
        return Err(GeomError::InvalidAsset(
            "sweep requires profile >= 3 points and path >= 2 points".into(),
        ));
    }
    let prof = ensure_ccw_2d(profile);
    let m = prof.len();
    let n_pts = path.len();
    let path_v: Vec<Vec3> = path.iter().map(|&p| Vec3::from_array(p)).collect();

    // Compute tangents & Bishop (Parallel Transport) frames
    let mut tangents = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let dir = if closed_path {
            path_v[(i + 1) % n_pts] - path_v[(i + n_pts - 1) % n_pts]
        } else if i == 0 {
            path_v[1] - path_v[0]
        } else if i + 1 == n_pts {
            path_v[n_pts - 1] - path_v[n_pts - 2]
        } else {
            path_v[i + 1] - path_v[i - 1]
        };
        tangents.push(if dir.length_squared() > 1e-10 {
            dir.normalize()
        } else {
            Vec3::Z
        });
    }

    let t0 = tangents[0];
    let up_ref = if t0.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let mut frame_x = up_ref.cross(t0).normalize();
    let mut frames: Vec<(Vec3, Vec3, Vec3)> = Vec::with_capacity(n_pts);
    frames.push((frame_x, t0.cross(frame_x).normalize(), t0));

    for i in 1..n_pts {
        let prev_t = tangents[i - 1];
        let curr_t = tangents[i];
        let rot = Quat::from_rotation_arc(prev_t, curr_t);
        frame_x = (rot * frame_x).normalize();
        let frame_y = curr_t.cross(frame_x).normalize();
        frame_x = frame_y.cross(curr_t).normalize();
        frames.push((frame_x, frame_y, curr_t));
    }

    let ring_coords = |station_idx: usize| -> Vec<Vec3> {
        let u = if closed_path {
            station_idx as f32 / n_pts as f32
        } else {
            station_idx as f32 / (n_pts - 1) as f32
        };
        let sc = 1.0 + (scale_end - 1.0) * u;
        let tw = (twist_deg * u).to_radians();
        let (ct, st) = (tw.cos(), tw.sin());
        let (fx, fy, _) = frames[station_idx];
        let p_c = path_v[station_idx];
        prof.iter()
            .map(|&[px, py]| {
                let rx = (px * ct - py * st) * sc;
                let ry = (px * st + py * ct) * sc;
                p_c + fx * rx + fy * ry
            })
            .collect()
    };

    let mut stations: Vec<Vec<Vec3>> = (0..n_pts).map(ring_coords).collect();
    if closed_path {
        stations.push(stations[0].clone());
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for seg in 0..(stations.len() - 1) {
        let r0 = &stations[seg];
        let r1 = &stations[seg + 1];
        for j in 0..m {
            let jn = (j + 1) % m;
            // Ring r0->r1 in forward tangent T with CCW prof: edge p_j -> p_jn x (r1 - r0) points OUTWARD
            let a0 = r0[j];
            let b0 = r0[jn];
            let b1 = r1[jn];
            let a1 = r1[j];
            let nrm = (b0 - a0).cross(a1 - a0).normalize_or_zero().to_array();
            let base = positions.len() as u32;
            positions.extend_from_slice(&[a0.to_array(), b0.to_array(), b1.to_array(), a1.to_array()]);
            normals.extend_from_slice(&[nrm; 4]);
            uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
            indices.push([base, base + 1, base + 2]);
            indices.push([base, base + 2, base + 3]);
        }
    }

    // End caps when open path
    if !closed_path {
        let mut flat = Vec::with_capacity(m * 2);
        for &[x, y] in &prof {
            flat.push(x as f64);
            flat.push(y as f64);
        }
        if let Ok(tris) = earcutr::earcut(&flat, &[], 2) {
            // Start cap facing -T0
            let start_base = positions.len() as u32;
            let start_n = (-tangents[0]).to_array();
            for &p in &stations[0] {
                positions.push(p.to_array());
                normals.push(start_n);
                uvs.push([0.5, 0.5]);
            }
            for tri in tris.chunks_exact(3) {
                let (i0, i1, i2) = (
                    start_base + tri[0] as u32,
                    start_base + tri[1] as u32,
                    start_base + tri[2] as u32,
                );
                let p0 = Vec3::from_array(positions[i0 as usize]);
                let p1 = Vec3::from_array(positions[i1 as usize]);
                let p2 = Vec3::from_array(positions[i2 as usize]);
                if (p1 - p0).cross(p2 - p0).dot(-tangents[0]) >= 0.0 {
                    indices.push([i0, i1, i2]);
                } else {
                    indices.push([i0, i2, i1]);
                }
            }

            // End cap facing +T_last
            let end_base = positions.len() as u32;
            let t_last = tangents[n_pts - 1];
            let end_n = t_last.to_array();
            for &p in &stations[stations.len() - 1] {
                positions.push(p.to_array());
                normals.push(end_n);
                uvs.push([0.5, 0.5]);
            }
            for tri in tris.chunks_exact(3) {
                let (i0, i1, i2) = (
                    end_base + tri[0] as u32,
                    end_base + tri[1] as u32,
                    end_base + tri[2] as u32,
                );
                let p0 = Vec3::from_array(positions[i0 as usize]);
                let p1 = Vec3::from_array(positions[i1 as usize]);
                let p2 = Vec3::from_array(positions[i2 as usize]);
                if (p1 - p0).cross(p2 - p0).dot(t_last) >= 0.0 {
                    indices.push([i0, i1, i2]);
                } else {
                    indices.push([i0, i2, i1]);
                }
            }
        }
    }

    Ok(TriangleMesh::from_raw(positions, normals, uvs, indices))
}

struct GlyphContourCollector {
    contours: Vec<Vec<[f32; 2]>>,
    current: Vec<[f32; 2]>,
    last: [f32; 2],
    curve_steps: usize,
}

impl GlyphContourCollector {
    fn new(curve_steps: u32) -> Self {
        Self {
            contours: Vec::new(),
            current: Vec::new(),
            last: [0.0, 0.0],
            curve_steps: curve_steps.clamp(2, 32) as usize,
        }
    }

    fn push_pt(&mut self, p: [f32; 2]) {
        if let Some(&prev) = self.current.last() {
            let dx = p[0] - prev[0];
            let dy = p[1] - prev[1];
            if dx * dx + dy * dy < 1e-10 {
                return;
            }
        }
        self.current.push(p);
        self.last = p;
    }
}

impl OutlineBuilder for GlyphContourCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        if self.current.len() >= 3 {
            self.contours.push(std::mem::take(&mut self.current));
        } else {
            self.current.clear();
        }
        self.push_pt([x, y]);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.push_pt([x, y]);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.last;
        for step in 1..=self.curve_steps {
            let t = step as f32 / self.curve_steps as f32;
            let u = 1.0 - t;
            let px = u * u * p0[0] + 2.0 * u * t * x1 + t * t * x;
            let py = u * u * p0[1] + 2.0 * u * t * y1 + t * t * y;
            self.push_pt([px, py]);
        }
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.last;
        for step in 1..=self.curve_steps {
            let t = step as f32 / self.curve_steps as f32;
            let u = 1.0 - t;
            let px = u * u * u * p0[0]
                + 3.0 * u * u * t * x1
                + 3.0 * u * t * t * x2
                + t * t * t * x;
            let py = u * u * u * p0[1]
                + 3.0 * u * u * t * y1
                + 3.0 * u * t * t * y2
                + t * t * t * y;
            self.push_pt([px, py]);
        }
    }

    fn close(&mut self) {
        if self.current.len() >= 2 {
            let first = self.current[0];
            let last = *self.current.last().unwrap();
            let dx = first[0] - last[0];
            let dy = first[1] - last[1];
            if dx * dx + dy * dy < 1e-10 {
                self.current.pop();
            }
        }
        if self.current.len() >= 3 {
            self.contours.push(std::mem::take(&mut self.current));
        } else {
            self.current.clear();
        }
    }
}

fn load_font_bytes(
    font_path: Option<&str>,
    font_family: Option<&str>,
) -> Result<(Vec<u8>, u32), GeomError> {
    if let Some(fp) = font_path {
        let bytes = std::fs::read(Path::new(fp))?;
        return Ok((bytes, 0));
    }

    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    let id = if let Some(fam) = font_family {
        db.query(&fontdb::Query {
            families: &[fontdb::Family::Name(fam), fontdb::Family::SansSerif],
            ..Default::default()
        })
    } else {
        db.query(&fontdb::Query {
            families: &[fontdb::Family::SansSerif],
            ..Default::default()
        })
    }
    .or_else(|| db.faces().next().map(|f| f.id))
    .ok_or_else(|| {
        GeomError::InvalidAsset(
            "no font available on system for text_3d; provide font_path explicitly".into(),
        )
    })?;

    db.with_face_data(id, |data, face_index| (data.to_vec(), face_index))
        .ok_or_else(|| GeomError::InvalidAsset("failed to read font face bytes".into()))
}

pub fn build_text3d(
    text: &str,
    font_path: Option<&str>,
    font_family: Option<&str>,
    size_m: f32,
    depth: f32,
    bevel_size: f32,
    curve_steps: u32,
    letter_spacing: f32,
) -> Result<TriangleMesh, GeomError> {
    if text.is_empty() {
        return Err(GeomError::InvalidAsset("text_3d text cannot be empty".into()));
    }
    let (font_bytes, face_idx) = load_font_bytes(font_path, font_family)?;
    let face = Face::parse(&font_bytes, face_idx)
        .map_err(|e| GeomError::InvalidAsset(format!("failed to parse font: {e}")))?;

    let upem = (face.units_per_em() as f32).max(1.0);
    let scale = size_m / upem;
    let mut cursor_x = 0.0f32;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for ch in text.chars() {
        let Some(glyph_id) = face.glyph_index(ch) else {
            cursor_x += 0.35 * size_m + letter_spacing * size_m;
            continue;
        };
        let advance = face
            .glyph_hor_advance(glyph_id)
            .map(|a| a as f32 * scale)
            .unwrap_or(0.45 * size_m);

        let mut collector = GlyphContourCollector::new(curve_steps);
        face.outline_glyph(glyph_id, &mut collector);

        let contours: Vec<Vec<[f32; 2]>> = collector
            .contours
            .into_iter()
            .filter(|c| signed_area_2d(c).abs() > 1e-3)
            .map(|c| {
                c.into_iter()
                    .map(|p| [cursor_x + p[0] * scale, p[1] * scale])
                    .collect()
            })
            .collect();

        if !contours.is_empty() {
            // Even nesting parity = outer contour; odd parity = hole inside nearest outer
            let nc = contours.len();
            let mut depths = vec![0usize; nc];
            let mut parents: Vec<Option<usize>> = vec![None; nc];
            let areas: Vec<f32> = contours.iter().map(|c| signed_area_2d(c).abs()).collect();

            for i in 0..nc {
                let sample = contours[i][0];
                let mut best_parent: Option<(usize, f32)> = None;
                let mut d = 0usize;
                for j in 0..nc {
                    if i == j {
                        continue;
                    }
                    if areas[j] > areas[i] && point_in_poly_2d(sample, &contours[j]) {
                        d += 1;
                        if best_parent.map_or(true, |(_, ba)| areas[j] < ba) {
                            best_parent = Some((j, areas[j]));
                        }
                    }
                }
                depths[i] = d;
                parents[i] = best_parent.map(|(p, _)| p);
            }

            for i in 0..nc {
                if depths[i] % 2 == 0 {
                    let mut holes_for_i = Vec::new();
                    for j in 0..nc {
                        if depths[j] % 2 == 1 && parents[j] == Some(i) {
                            holes_for_i.push(contours[j].clone());
                        }
                    }
                    if let Ok(mesh) = build_extrude(&contours[i], &holes_for_i, depth, bevel_size, 1) {
                        let base = positions.len() as u32;
                        positions.extend_from_slice(&mesh.positions);
                        normals.extend_from_slice(&mesh.normals);
                        uvs.extend_from_slice(&mesh.uvs);
                        for [a, b, c] in mesh.indices {
                            indices.push([base + a, base + b, base + c]);
                        }
                    }
                }
            }
        }

        cursor_x += advance + letter_spacing * size_m;
    }

    if indices.is_empty() {
        return Err(GeomError::InvalidAsset(format!(
            "text_3d '{text}' produced zero outline triangles"
        )));
    }

    // Center X and rest Y baseline cleanly around local origin
    let raw_aabb = crate::primitives::compute_aabb(&positions);
    let cx = 0.5 * (raw_aabb.min[0] + raw_aabb.max[0]);
    let cy = 0.5 * (raw_aabb.min[1] + raw_aabb.max[1]);
    for p in &mut positions {
        p[0] -= cx;
        p[1] -= cy;
    }

    Ok(TriangleMesh::from_raw(positions, normals, uvs, indices))
}
