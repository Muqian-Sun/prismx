use crate::cache::SessionAssetCache;
use crate::primitives::{build_geometry_mesh, transform_mesh, TriangleMesh};
use crate::GeomError;
use glam::Vec3;
use manifold_rust::manifold::Manifold;
use manifold_rust::types::{Error as ManifoldError, MeshGL};
use prismx_ir::{CsgOp, CsgOperand};
use std::collections::HashMap;

fn resolve_csg_operand_mesh(
    op: &CsgOperand,
    cache: Option<&mut SessionAssetCache>,
) -> Result<TriangleMesh, GeomError> {
    let (local_mesh, _) = build_geometry_mesh(&op.geometry, cache)?;
    let mat = op.transform.to_mat4();
    Ok(transform_mesh(&local_mesh, mat))
}

fn triangle_mesh_to_manifold(mesh: &TriangleMesh) -> Result<Manifold, GeomError> {
    // Weld coincident vertices cleanly so UV/normal seams and slight trig drift (e.g. sin(TAU))
    // become watertight topological manifolds before importing into manifold-rust.
    const WELD_SCALE: f64 = 100_000.0; // 1e-5 m
    let mut pos_to_idx: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(mesh.positions.len());
    let mut vert_properties = Vec::with_capacity(mesh.positions.len() * 3);
    let mut remap = Vec::with_capacity(mesh.positions.len());

    for &p in &mesh.positions {
        let key = (
            (p[0] as f64 * WELD_SCALE).round() as i64,
            (p[1] as f64 * WELD_SCALE).round() as i64,
            (p[2] as f64 * WELD_SCALE).round() as i64,
        );
        let next_idx = (vert_properties.len() / 3) as u32;
        let idx = *pos_to_idx.entry(key).or_insert_with(|| {
            vert_properties.push(p[0]);
            vert_properties.push(p[1]);
            vert_properties.push(p[2]);
            next_idx
        });
        remap.push(idx);
    }

    let mut tri_verts = Vec::with_capacity(mesh.indices.len() * 3);
    for &[i0, i1, i2] in &mesh.indices {
        let r0 = remap[i0 as usize];
        let r1 = remap[i1 as usize];
        let r2 = remap[i2 as usize];
        if r0 == r1 || r1 == r2 || r0 == r2 {
            continue;
        }
        tri_verts.push(r0);
        tri_verts.push(r1);
        tri_verts.push(r2);
    }
    let mut mgl = MeshGL {
        num_prop: 3,
        vert_properties,
        tri_verts,
        tolerance: 1e-5,
        ..Default::default()
    };
    mgl.merge();

    let manifold = Manifold::from_mesh_gl_robust(&mgl);
    if manifold.status() != ManifoldError::NoError {
        return Err(GeomError::InvalidAsset(format!(
            "CSG operand is not a closed orientable solid: {}",
            manifold.status().to_str()
        )));
    }
    Ok(manifold)
}

fn manifold_to_triangle_mesh(manifold: &Manifold) -> Result<TriangleMesh, GeomError> {
    if manifold.status() != ManifoldError::NoError {
        return Err(GeomError::InvalidAsset(format!(
            "CSG operation failed: {}",
            manifold.status().to_str()
        )));
    }
    let mgl = manifold.get_mesh_gl(-1);
    let stride = (mgl.num_prop as usize).max(3);
    let tri_count = mgl.tri_verts.len() / 3;
    if tri_count == 0 || mgl.vert_properties.len() < stride {
        return Err(GeomError::InvalidAsset(
            "CSG boolean resulted in an empty mesh".into(),
        ));
    }

    // Flat-faceted per-triangle emission preserves crisp machined Boolean crease edges
    // and guarantees 100% consistent outward CCW winding across every face.
    let mut positions = Vec::with_capacity(tri_count * 3);
    let mut normals = Vec::with_capacity(tri_count * 3);
    let mut uvs = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count);

    let read_pos = |vi: u32| -> [f32; 3] {
        let off = (vi as usize) * stride;
        [
            mgl.vert_properties[off],
            mgl.vert_properties[off + 1],
            mgl.vert_properties[off + 2],
        ]
    };

    for tri in mgl.tri_verts.chunks_exact(3) {
        let p0 = read_pos(tri[0]);
        let p1 = read_pos(tri[1]);
        let p2 = read_pos(tri[2]);
        let e1 = Vec3::from_array(p1) - Vec3::from_array(p0);
        let e2 = Vec3::from_array(p2) - Vec3::from_array(p0);
        let cr = e1.cross(e2);
        let len_sq = cr.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-24 {
            continue;
        }
        let n = (cr / len_sq.sqrt()).to_array();
        let base = positions.len() as u32;
        positions.extend_from_slice(&[p0, p1, p2]);
        normals.extend_from_slice(&[n, n, n]);
        uvs.extend_from_slice(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        indices.push([base, base + 1, base + 2]);
    }

    if indices.is_empty() {
        return Err(GeomError::InvalidAsset(
            "CSG boolean produced only degenerate triangles".into(),
        ));
    }

    Ok(TriangleMesh::from_raw(positions, normals, uvs, indices))
}

pub fn build_csg(
    op: CsgOp,
    left: &CsgOperand,
    right: &CsgOperand,
    mut cache: Option<&mut SessionAssetCache>,
) -> Result<TriangleMesh, GeomError> {
    let left_mesh = resolve_csg_operand_mesh(left, cache.as_deref_mut())?;
    let right_mesh = resolve_csg_operand_mesh(right, cache)?;
    let ml = triangle_mesh_to_manifold(&left_mesh)?;
    let mr = triangle_mesh_to_manifold(&right_mesh)?;

    let out = match op {
        CsgOp::Union => ml.union(&mr),
        CsgOp::Difference => ml.difference(&mr),
        CsgOp::Intersection => ml.intersection(&mr),
    };
    manifold_to_triangle_mesh(&out)
}
