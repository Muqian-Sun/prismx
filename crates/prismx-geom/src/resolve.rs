use crate::bvh::{SceneBvh, WorldTri};
use crate::cache::SessionAssetCache;
use crate::loader::LoadedMaterial;
use crate::primitives::{build_geometry_mesh, compute_aabb, Aabb3, TriangleMesh};
use crate::GeomError;
use glam::{Mat3, Mat4, Vec3};
use prismx_ir::{GeometrySpec, SceneDocument, TransformSpec};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct ResolvedObject {
    pub index: usize,
    pub id: String,
    pub geometry: GeometrySpec,
    pub material_name: Option<String>,
    pub loaded_material: Option<LoadedMaterial>,
    pub local_mesh: TriangleMesh,
    pub transform: TransformSpec,
    pub model_matrix: Mat4,
    pub world_aabb: Aabb3,
    pub forward_axis: [f32; 3],
    pub visible: bool,
    pub is_static_support: bool,
}

impl ResolvedObject {
    pub fn recompute_world_bounds(&mut self) {
        self.model_matrix = self.transform.to_mat4();
        let mut aabb = Aabb3::empty();
        // Exact AABB from transformed mesh vertices (tighter than transforming 8 local AABB corners)
        if self.local_mesh.positions.is_empty() {
            for c in self.local_mesh.local_aabb.corners() {
                aabb.include_point(self.model_matrix.transform_point3(Vec3::from_array(c)).to_array());
            }
        } else {
            for &p in &self.local_mesh.positions {
                aabb.include_point(self.model_matrix.transform_point3(Vec3::from_array(p)).to_array());
            }
        }
        self.world_aabb = if aabb.is_valid() {
            aabb
        } else {
            compute_aabb(&[])
        };
    }

    pub fn world_forward_dir(&self) -> Vec3 {
        let local_fwd = Vec3::from_array(self.forward_axis).normalize_or_zero();
        let q = self.transform.rotation_quat();
        let dir = q * if local_fwd.length_squared() > 1e-6 {
            local_fwd
        } else {
            Vec3::Z
        };
        dir.normalize_or_zero()
    }
}

pub fn resolve_scene_objects(
    scene: &SceneDocument,
    mut cache: Option<&mut SessionAssetCache>,
) -> Result<Vec<ResolvedObject>, GeomError> {
    let mut out = Vec::with_capacity(scene.objects.len());
    for (index, obj) in scene.objects.iter().enumerate() {
        let (local_mesh, loaded_material) =
            build_geometry_mesh(&obj.geometry, cache.as_deref_mut())?;
        let mut resolved = ResolvedObject {
            index,
            id: obj.id.clone(),
            geometry: obj.geometry.clone(),
            material_name: obj.material.clone(),
            loaded_material,
            local_mesh,
            transform: obj.transform,
            model_matrix: Mat4::IDENTITY,
            world_aabb: Aabb3::empty(),
            forward_axis: obj.forward_axis,
            visible: obj.visible,
            is_static_support: obj.is_static_support,
        };
        resolved.recompute_world_bounds();
        out.push(resolved);
    }
    Ok(out)
}

pub fn build_world_bvh(
    objects: &[ResolvedObject],
    material_indices: &BTreeMap<String, u32>,
) -> SceneBvh {
    let mut tris = Vec::new();
    for obj in objects {
        if !obj.visible {
            continue;
        }
        let m = obj.model_matrix;
        let normal_mat = Mat3::from_mat4(m).inverse().transpose();
        let mat_idx = obj
            .material_name
            .as_ref()
            .and_then(|name| material_indices.get(name).copied())
            .unwrap_or(0);

        let pos = &obj.local_mesh.positions;
        let nrm = &obj.local_mesh.normals;
        let uv = &obj.local_mesh.uvs;
        for &[i0, i1, i2] in &obj.local_mesh.indices {
            let p0 = m.transform_point3(Vec3::from_array(pos[i0 as usize])).to_array();
            let p1 = m.transform_point3(Vec3::from_array(pos[i1 as usize])).to_array();
            let p2 = m.transform_point3(Vec3::from_array(pos[i2 as usize])).to_array();
            let n0 = (normal_mat * Vec3::from_array(nrm[i0 as usize])).normalize_or_zero().to_array();
            let n1 = (normal_mat * Vec3::from_array(nrm[i1 as usize])).normalize_or_zero().to_array();
            let n2 = (normal_mat * Vec3::from_array(nrm[i2 as usize])).normalize_or_zero().to_array();
            tris.push(WorldTri {
                object_idx: obj.index as u32,
                material_idx: mat_idx,
                p0,
                p1,
                p2,
                n0,
                n1,
                n2,
                uv0: uv[i0 as usize],
                uv1: uv[i1 as usize],
                uv2: uv[i2 as usize],
            });
        }
    }
    SceneBvh::build(tris)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::build_primitive_mesh;

    #[test]
    fn all_primitives_have_outward_ccw_winding() {
        let specs = [
            GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            GeometrySpec::Sphere {
                radius: 0.5,
                segments: 16,
                rings: 8,
            },
            GeometrySpec::Cylinder {
                radius_top: 0.3,
                radius_bottom: 0.5,
                height: 1.0,
                segments: 16,
            },
            GeometrySpec::Plane {
                width: 2.0,
                depth: 2.0,
            },
            GeometrySpec::Cone {
                radius: 0.5,
                height: 1.0,
                segments: 16,
            },
            GeometrySpec::Torus {
                major_radius: 1.0,
                minor_radius: 0.25,
                major_segments: 16,
                minor_segments: 8,
            },
        ];

        for spec in specs {
            let mesh = build_primitive_mesh(&spec).unwrap();
            assert!(!mesh.indices.is_empty(), "{spec:?} had no triangles");
            for &[i0, i1, i2] in &mesh.indices {
                let p0 = Vec3::from_array(mesh.positions[i0 as usize]);
                let p1 = Vec3::from_array(mesh.positions[i1 as usize]);
                let p2 = Vec3::from_array(mesh.positions[i2 as usize]);
                let face_n = (p1 - p0).cross(p2 - p0);
                let n0 = Vec3::from_array(mesh.normals[i0 as usize]);
                assert!(
                    face_n.dot(n0) > 0.0,
                    "{spec:?} had inverted winding: face_n={face_n:?}, n0={n0:?}"
                );
            }
        }
    }
}
