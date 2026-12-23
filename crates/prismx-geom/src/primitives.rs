use crate::cache::SessionAssetCache;
use crate::loader::load_asset_meshes;
use crate::GeomError;
use glam::{Mat3, Mat4, Vec3};
use prismx_ir::GeometrySpec;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb3 {
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min[0].is_finite()
            && self.max[0].is_finite()
            && self.min[0] <= self.max[0]
            && self.min[1] <= self.max[1]
            && self.min[2] <= self.max[2]
    }

    pub fn size(&self) -> [f32; 3] {
        [
            (self.max[0] - self.min[0]).max(0.0),
            (self.max[1] - self.min[1]).max(0.0),
            (self.max[2] - self.min[2]).max(0.0),
        ]
    }

    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    pub fn volume(&self) -> f32 {
        let s = self.size();
        s[0] * s[1] * s[2]
    }

    pub fn include_point(&mut self, p: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }

    pub fn merge(&mut self, other: &Aabb3) {
        if !other.is_valid() {
            return;
        }
        self.include_point(other.min);
        self.include_point(other.max);
    }

    pub fn corners(&self) -> [[f32; 3]; 8] {
        let [x0, y0, z0] = self.min;
        let [x1, y1, z1] = self.max;
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x0, y1, z0],
            [x1, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x0, y1, z1],
            [x1, y1, z1],
        ]
    }
}

#[derive(Debug, Clone)]
pub struct TriangleMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<[u32; 3]>,
    pub local_aabb: Aabb3,
}

impl TriangleMesh {
    pub fn from_raw(
        mut positions: Vec<[f32; 3]>,
        mut normals: Vec<[f32; 3]>,
        mut uvs: Vec<[f32; 2]>,
        indices: Vec<[u32; 3]>,
    ) -> Self {
        let indices = filter_degenerate_tris(&positions, &indices);
        if uvs.len() != positions.len() {
            uvs.resize(positions.len(), [0.0, 0.0]);
        }
        if normals.len() != positions.len() {
            normals = compute_smooth_normals(&positions, &indices);
        } else {
            ensure_normals(&positions, &indices, &mut normals);
        }
        // Replace any non-finite positions safely
        for p in &mut positions {
            if !p.iter().all(|v| v.is_finite()) {
                *p = [0.0, 0.0, 0.0];
            }
        }
        let local_aabb = compute_aabb(&positions);
        Self {
            positions,
            normals,
            uvs,
            indices,
            local_aabb,
        }
    }
}

pub fn compute_aabb(positions: &[[f32; 3]]) -> Aabb3 {
    let mut aabb = Aabb3::empty();
    for &p in positions {
        if p.iter().all(|x| x.is_finite()) {
            aabb.include_point(p);
        }
    }
    if !aabb.is_valid() {
        Aabb3 {
            min: [0.0; 3],
            max: [0.0; 3],
        }
    } else {
        aabb
    }
}

pub fn filter_degenerate_tris(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[u32; 3]> {
    let n = positions.len() as u32;
    indices
        .iter()
        .copied()
        .filter(|&[i0, i1, i2]| {
            if i0 >= n || i1 >= n || i2 >= n || i0 == i1 || i1 == i2 || i0 == i2 {
                return false;
            }
            let p0 = Vec3::from_array(positions[i0 as usize]);
            let p1 = Vec3::from_array(positions[i1 as usize]);
            let p2 = Vec3::from_array(positions[i2 as usize]);
            let area2_sq = (p1 - p0).cross(p2 - p0).length_squared();
            area2_sq.is_finite() && area2_sq > 1e-24
        })
        .collect()
}

pub fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for &[i0, i1, i2] in indices {
        let p0 = Vec3::from_array(positions[i0 as usize]);
        let p1 = Vec3::from_array(positions[i1 as usize]);
        let p2 = Vec3::from_array(positions[i2 as usize]);
        let n = (p1 - p0).cross(p2 - p0);
        accum[i0 as usize] += n;
        accum[i1 as usize] += n;
        accum[i2 as usize] += n;
    }
    accum
        .into_iter()
        .map(|v| {
            let len = v.length();
            if len > 1e-8 && len.is_finite() {
                (v / len).to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

pub fn ensure_normals(positions: &[[f32; 3]], indices: &[[u32; 3]], normals: &mut Vec<[f32; 3]>) {
    let fallback = compute_smooth_normals(positions, indices);
    for (idx, n) in normals.iter_mut().enumerate() {
        let v = Vec3::from_array(*n);
        let len = v.length();
        if !len.is_finite() || len <= 1e-6 {
            *n = fallback[idx];
        } else {
            *n = (v / len).to_array();
        }
    }
}

pub fn transform_mesh(mesh: &TriangleMesh, matrix: Mat4) -> TriangleMesh {
    let normal_mat = Mat3::from_mat4(matrix).inverse().transpose();
    let positions: Vec<[f32; 3]> = mesh
        .positions
        .iter()
        .map(|&p| matrix.transform_point3(Vec3::from_array(p)).to_array())
        .collect();
    let normals: Vec<[f32; 3]> = mesh
        .normals
        .iter()
        .map(|&n| {
            let tn = normal_mat * Vec3::from_array(n);
            let len = tn.length();
            if len > 1e-8 && len.is_finite() {
                (tn / len).to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect();
    let local_aabb = compute_aabb(&positions);
    TriangleMesh {
        positions,
        normals,
        uvs: mesh.uvs.clone(),
        indices: mesh.indices.clone(),
        local_aabb,
    }
}

pub fn build_primitive_mesh(spec: &GeometrySpec) -> Option<TriangleMesh> {
    match spec {
        GeometrySpec::Box { size } => Some(build_box(*size)),
        GeometrySpec::Sphere {
            radius,
            segments,
            rings,
        } => Some(build_sphere(*radius, *segments, *rings)),
        GeometrySpec::Cylinder {
            radius_top,
            radius_bottom,
            height,
            segments,
        } => Some(build_cylinder(*radius_top, *radius_bottom, *height, *segments)),
        GeometrySpec::Plane { width, depth } => Some(build_plane(*width, *depth)),
        GeometrySpec::Cone {
            radius,
            height,
            segments,
        } => Some(build_cylinder(0.0, *radius, *height, *segments)),
        GeometrySpec::Torus {
            major_radius,
            minor_radius,
            major_segments,
            minor_segments,
        } => Some(build_torus(
            *major_radius,
            *minor_radius,
            *major_segments,
            *minor_segments,
        )),
        GeometrySpec::BevelBox {
            size,
            bevel_radius,
            bevel_segments,
        } => Some(crate::procedural::build_bevel_box(
            *size,
            *bevel_radius,
            *bevel_segments,
        )),
        GeometrySpec::Gltf { .. }
        | GeometrySpec::Obj { .. }
        | GeometrySpec::Extrude { .. }
        | GeometrySpec::Lathe { .. }
        | GeometrySpec::Sweep { .. }
        | GeometrySpec::Text3D { .. }
        | GeometrySpec::Csg { .. } => None,
    }
}

pub fn build_geometry_mesh(
    spec: &GeometrySpec,
    cache: Option<&mut SessionAssetCache>,
) -> Result<(TriangleMesh, Option<crate::loader::LoadedMaterial>), GeomError> {
    if let Some(m) = build_primitive_mesh(spec) {
        return Ok((m, None));
    }
    match spec {
        GeometrySpec::Extrude {
            profile,
            holes,
            depth,
            bevel_size,
            bevel_segments,
        } => Ok((
            crate::procedural::build_extrude(
                profile,
                holes,
                *depth,
                *bevel_size,
                *bevel_segments,
            )?,
            None,
        )),
        GeometrySpec::Lathe {
            profile,
            segments,
            phi_start_deg,
            phi_length_deg,
        } => Ok((
            crate::procedural::build_lathe(
                profile,
                *segments,
                *phi_start_deg,
                *phi_length_deg,
            )?,
            None,
        )),
        GeometrySpec::Sweep {
            profile,
            path,
            closed_path,
            scale_end,
            twist_deg,
        } => Ok((
            crate::procedural::build_sweep(
                profile,
                path,
                *closed_path,
                *scale_end,
                *twist_deg,
            )?,
            None,
        )),
        GeometrySpec::Text3D {
            text,
            font_path,
            font_family,
            size_m,
            depth,
            bevel_size,
            curve_steps,
            letter_spacing,
        } => Ok((
            crate::procedural::build_text3d(
                text,
                font_path.as_deref(),
                font_family.as_deref(),
                *size_m,
                *depth,
                *bevel_size,
                *curve_steps,
                *letter_spacing,
            )?,
            None,
        )),
        GeometrySpec::Csg { op, left, right } => Ok((
            crate::csg::build_csg(*op, left, right, cache)?,
            None,
        )),
        _ => {
            let asset = load_asset_meshes(spec, cache)?;
            Ok((asset.mesh.clone(), asset.default_material.clone()))
        }
    }
}

fn build_box(size: [f32; 3]) -> TriangleMesh {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        // +Z
        ([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], [0.0, 0.0, 1.0]),
        // -Z
        ([[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]], [0.0, 0.0, -1.0]),
        // +X
        ([[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]], [1.0, 0.0, 0.0]),
        // -X
        ([[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]], [-1.0, 0.0, 0.0]),
        // +Y
        ([[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]], [0.0, 1.0, 0.0]),
        // -Y
        ([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]], [0.0, -1.0, 0.0]),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut uvs = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(12);
    for (quad, n) in faces {
        let base = positions.len() as u32;
        positions.extend_from_slice(&quad);
        normals.extend_from_slice(&[n; 4]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        indices.push([base, base + 1, base + 2]);
        indices.push([base, base + 2, base + 3]);
    }
    TriangleMesh::from_raw(positions, normals, uvs, indices)
}

fn build_plane(width: f32, depth: f32) -> TriangleMesh {
    let hx = width * 0.5;
    let hz = depth * 0.5;
    // CCW from above (+Y): (-x,0,+z) -> (+x,0,+z) -> (+x,0,-z) -> (-x,0,-z)
    let positions = vec![
        [-hx, 0.0, hz],
        [hx, 0.0, hz],
        [hx, 0.0, -hz],
        [-hx, 0.0, -hz],
    ];
    let normals = vec![[0.0, 1.0, 0.0]; 4];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let indices = vec![[0, 1, 2], [0, 2, 3]];
    TriangleMesh::from_raw(positions, normals, uvs, indices)
}

fn build_sphere(radius: f32, segments: u32, rings: u32) -> TriangleMesh {
    let segs = segments.max(4);
    let rgs = rings.max(3);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for r in 0..=rgs {
        let v = r as f32 / rgs as f32;
        let phi = v * PI;
        let y = phi.cos();
        let sin_phi = phi.sin();
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let x = sin_phi * theta.cos();
            let z = sin_phi * theta.sin();
            positions.push([x * radius, y * radius, z * radius]);
            normals.push([x, y, z]);
            uvs.push([u, 1.0 - v]);
        }
    }

    let stride = segs + 1;
    for r in 0..rgs {
        for s in 0..segs {
            let a = r * stride + s;
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            if r != 0 {
                indices.push([a, d, b]);
            }
            if r + 1 != rgs {
                indices.push([b, d, c]);
            }
        }
    }
    TriangleMesh::from_raw(positions, normals, uvs, indices)
}

fn build_cylinder(radius_top: f32, radius_bottom: f32, height: f32, segments: u32) -> TriangleMesh {
    let segs = segments.max(4);
    let hy = height * 0.5;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let slope_y = radius_bottom - radius_top;
    // Side surface
    for ring in 0..=1 {
        let y = if ring == 0 { -hy } else { hy };
        let r = if ring == 0 { radius_bottom } else { radius_top };
        for s in 0..=segs {
            let u = s as f32 / segs as f32;
            let theta = u * TAU;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            positions.push([r * cos_t, y, -r * sin_t]);
            let n = Vec3::new(height * cos_t, slope_y, -height * sin_t).normalize_or_zero();
            normals.push(if n.length_squared() > 0.0 {
                n.to_array()
            } else {
                [cos_t, 0.0, -sin_t]
            });
            uvs.push([u, ring as f32]);
        }
    }

    let stride = segs + 1;
    for s in 0..segs {
        let b0 = s;
        let b1 = s + 1;
        let t0 = stride + s;
        let t1 = stride + s + 1;
        if radius_bottom > 1e-6 {
            indices.push([b0, b1, t1]);
        }
        if radius_top > 1e-6 {
            indices.push([b0, t1, t0]);
        }
    }

    // Bottom cap (-Y)
    if radius_bottom > 1e-6 {
        let center_idx = positions.len() as u32;
        positions.push([0.0, -hy, 0.0]);
        normals.push([0.0, -1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        let start = positions.len() as u32;
        for s in 0..segs {
            let theta = (s as f32 / segs as f32) * TAU;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            positions.push([radius_bottom * cos_t, -hy, -radius_bottom * sin_t]);
            normals.push([0.0, -1.0, 0.0]);
            uvs.push([0.5 + 0.5 * cos_t, 0.5 - 0.5 * sin_t]);
        }
        for s in 0..segs {
            let i1 = start + s;
            let i2 = start + (s + 1) % segs;
            indices.push([center_idx, i2, i1]);
        }
    }

    // Top cap (+Y)
    if radius_top > 1e-6 {
        let center_idx = positions.len() as u32;
        positions.push([0.0, hy, 0.0]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.5, 0.5]);
        let start = positions.len() as u32;
        for s in 0..segs {
            let theta = (s as f32 / segs as f32) * TAU;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            positions.push([radius_top * cos_t, hy, -radius_top * sin_t]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t]);
        }
        for s in 0..segs {
            let i1 = start + s;
            let i2 = start + (s + 1) % segs;
            indices.push([center_idx, i1, i2]);
        }
    }

    TriangleMesh::from_raw(positions, normals, uvs, indices)
}

fn build_torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> TriangleMesh {
    let maj = major_segments.max(6);
    let min_s = minor_segments.max(4);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=maj {
        let u = i as f32 / maj as f32;
        let phi = u * TAU;
        let cos_p = phi.cos();
        let sin_p = phi.sin();
        for j in 0..=min_s {
            let v = j as f32 / min_s as f32;
            let theta = v * TAU;
            let cos_t = theta.cos();
            let sin_t = theta.sin();

            let r = major_radius + minor_radius * cos_t;
            let x = r * cos_p;
            let y = minor_radius * sin_t;
            let z = -r * sin_p;

            let nx = cos_t * cos_p;
            let ny = sin_t;
            let nz = -cos_t * sin_p;

            positions.push([x, y, z]);
            normals.push([nx, ny, nz]);
            uvs.push([u, v]);
        }
    }

    let stride = min_s + 1;
    for i in 0..maj {
        for j in 0..min_s {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = b + 1;
            let d = a + 1;
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
    }

    TriangleMesh::from_raw(positions, normals, uvs, indices)
}
