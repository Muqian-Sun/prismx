use crate::bvh::{SceneBvh, WorldTri};
use crate::cache::SessionAssetCache;
use crate::loader::{evaluate_asset_mesh, load_asset_meshes, LoadedMaterial};
use crate::primitives::{build_geometry_mesh, compute_aabb, Aabb3, TriangleMesh};
use crate::GeomError;
use glam::{EulerRot, Mat3, Mat4, Vec3};
use prismx_ir::{AlignAxis, ArrayPatternSpec, GeometrySpec, SceneDocument, SceneObject, TransformSpec};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct ResolvedObject {
    pub index: usize,
    pub id: String,
    pub instance_group_id: Option<String>,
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

fn compose_transform(base: &TransformSpec, local: &TransformSpec) -> TransformSpec {
    let b_pos = Vec3::from_array(base.position);
    let b_rot = base.rotation_quat();
    let b_scl = Vec3::from_array(base.scale);

    let l_pos = Vec3::from_array(local.position);
    let l_rot = local.rotation_quat();
    let l_scl = Vec3::from_array(local.scale);

    let pos = b_pos + b_rot * (b_scl * l_pos);
    let rot = b_rot * l_rot;
    let scl = b_scl * l_scl;
    let (rz, ry, rx) = rot.to_euler(EulerRot::ZYX);
    TransformSpec {
        position: pos.to_array(),
        rotation_deg: [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()],
        scale: scl.to_array(),
    }
}

fn expand_instance_transforms(obj: &SceneObject) -> (Vec<TransformSpec>, bool) {
    if let Some(pat) = &obj.array_pattern {
        let mut out = Vec::new();
        match pat {
            ArrayPatternSpec::Linear { count, offset } => {
                let n = (*count).max(1);
                for k in 0..n {
                    let kf = k as f32;
                    let local = TransformSpec {
                        position: [offset[0] * kf, offset[1] * kf, offset[2] * kf],
                        ..Default::default()
                    };
                    out.push(compose_transform(&obj.transform, &local));
                }
            }
            ArrayPatternSpec::Grid {
                count_x,
                count_y,
                count_z,
                spacing,
            } => {
                let nx = (*count_x).max(1);
                let ny = (*count_y).max(1);
                let nz = (*count_z).max(1);
                for iy in 0..ny {
                    for iz in 0..nz {
                        for ix in 0..nx {
                            let local = TransformSpec {
                                position: [
                                    ix as f32 * spacing[0],
                                    iy as f32 * spacing[1],
                                    iz as f32 * spacing[2],
                                ],
                                ..Default::default()
                            };
                            out.push(compose_transform(&obj.transform, &local));
                        }
                    }
                }
            }
            ArrayPatternSpec::Radial {
                count,
                radius,
                axis,
                angle_deg,
                align_to_center,
            } => {
                let n = (*count).max(1);
                let span = angle_deg.to_radians();
                let full_circle = (angle_deg - 360.0).abs() < 1e-2;
                for k in 0..n {
                    let frac = if full_circle || n == 1 {
                        k as f32 / n as f32
                    } else {
                        k as f32 / (n - 1) as f32
                    };
                    let theta = frac * span;
                    let (c, s) = (theta.cos(), theta.sin());
                    let pos = match axis {
                        AlignAxis::Y => [radius * c, 0.0, radius * s],
                        AlignAxis::X => [0.0, radius * c, radius * s],
                        AlignAxis::Z => [radius * c, radius * s, 0.0],
                    };
                    let rot_deg = if *align_to_center {
                        let yaw = match axis {
                            AlignAxis::Y => -theta.to_degrees(),
                            AlignAxis::X => 0.0,
                            AlignAxis::Z => theta.to_degrees(),
                        };
                        match axis {
                            AlignAxis::Y => [0.0, yaw, 0.0],
                            AlignAxis::X => [theta.to_degrees(), 0.0, 0.0],
                            AlignAxis::Z => [0.0, 0.0, yaw],
                        }
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    let local = TransformSpec {
                        position: pos,
                        rotation_deg: rot_deg,
                        scale: [1.0, 1.0, 1.0],
                    };
                    out.push(compose_transform(&obj.transform, &local));
                }
            }
        }
        let is_group = out.len() > 1;
        return (out, is_group);
    }

    if !obj.instances.is_empty() {
        let out: Vec<TransformSpec> = obj
            .instances
            .iter()
            .map(|inst| compose_transform(&obj.transform, inst))
            .collect();
        let is_group = out.len() > 1;
        return (out, is_group);
    }

    (vec![obj.transform], false)
}

pub fn resolve_scene_objects(
    scene: &SceneDocument,
    mut cache: Option<&mut SessionAssetCache>,
) -> Result<Vec<ResolvedObject>, GeomError> {
    let mut out = Vec::with_capacity(scene.objects.len());
    for obj in &scene.objects {
        let (local_mesh, loaded_material) = match &obj.geometry {
            GeometrySpec::Gltf { .. }
                if obj.animation_clip.is_some()
                    || obj.animation_time_s.is_some()
                    || !obj.morph_weights.is_empty() =>
            {
                let asset = load_asset_meshes(&obj.geometry, cache.as_deref_mut())?;
                let evaluated = evaluate_asset_mesh(
                    &asset,
                    obj.animation_clip.as_deref(),
                    obj.animation_time_s.unwrap_or(0.0),
                    &obj.morph_weights,
                );
                (evaluated, asset.default_material.clone())
            }
            _ => build_geometry_mesh(&obj.geometry, cache.as_deref_mut())?,
        };

        let (transforms, is_group) = expand_instance_transforms(obj);
        let group_id = if is_group {
            Some(obj.id.clone())
        } else {
            None
        };

        for (k, xf) in transforms.into_iter().enumerate() {
            let inst_id = if k == 0 {
                obj.id.clone()
            } else {
                format!("{}#inst{}", obj.id, k)
            };
            let idx = out.len();
            let mut resolved = ResolvedObject {
                index: idx,
                id: inst_id,
                instance_group_id: group_id.clone(),
                geometry: obj.geometry.clone(),
                material_name: obj.material.clone(),
                loaded_material: loaded_material.clone(),
                local_mesh: local_mesh.clone(),
                transform: xf,
                model_matrix: Mat4::IDENTITY,
                world_aabb: Aabb3::empty(),
                forward_axis: obj.forward_axis,
                visible: obj.visible,
                is_static_support: obj.is_static_support,
            };
            resolved.recompute_world_bounds();
            out.push(resolved);
        }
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
    use crate::procedural::{build_bevel_box, build_extrude, build_lathe, build_sweep, build_text3d};
    use prismx_ir::{CsgOp, CsgOperand};

    fn assert_outward_ccw(mesh: &TriangleMesh, label: &str) {
        assert!(!mesh.indices.is_empty(), "{label} had no triangles");
        for &[i0, i1, i2] in &mesh.indices {
            let p0 = Vec3::from_array(mesh.positions[i0 as usize]);
            let p1 = Vec3::from_array(mesh.positions[i1 as usize]);
            let p2 = Vec3::from_array(mesh.positions[i2 as usize]);
            let face_n = (p1 - p0).cross(p2 - p0);
            let n0 = Vec3::from_array(mesh.normals[i0 as usize]);
            assert!(
                face_n.dot(n0) > 0.0,
                "{label} had inverted winding: face_n={face_n:?}, n0={n0:?}"
            );
        }
    }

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
            assert_outward_ccw(&mesh, &format!("{spec:?}"));
        }
    }

    #[test]
    fn procedural_extrude_lathe_sweep_bevel_and_csg_hole_work() {
        // Extrude square with square hole
        let ext = build_extrude(
            &[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            &[vec![[-0.4, -0.4], [0.4, -0.4], [0.4, 0.4], [-0.4, 0.4]]],
            0.5,
            0.05,
            2,
        )
        .unwrap();
        assert_outward_ccw(&ext, "extrude_with_hole");

        let bevel = build_bevel_box([1.2, 0.8, 0.6], 0.1, 3);
        assert_outward_ccw(&bevel, "bevel_box");
        for axis in 0..3 {
            assert!(
                (bevel.local_aabb.min[axis] + bevel.local_aabb.max[axis]).abs() < 1e-5,
                "bevel_box axis {axis} AABB not symmetric: {:?} .. {:?}",
                bevel.local_aabb.min,
                bevel.local_aabb.max
            );
        }
        let inv_v = 1.0 / bevel.positions.len() as f32;
        let centroid = bevel.positions.iter().fold([0.0f32; 3], |acc, p| {
            [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]
        });
        assert!(
            (centroid[0] * inv_v).abs() < 1e-5
                && (centroid[1] * inv_v).abs() < 1e-5
                && (centroid[2] * inv_v).abs() < 1e-5,
            "bevel_box vertex centroid not symmetric around origin: {:?}",
            [centroid[0] * inv_v, centroid[1] * inv_v, centroid[2] * inv_v]
        );

        let lathe = build_lathe(&[[0.4, 0.0], [0.6, 0.5], [0.3, 1.0]], 20, 0.0, 360.0).unwrap();
        assert_outward_ccw(&lathe, "lathe");

        let sweep = build_sweep(
            &[[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
            &[[0.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.5, 2.0, 1.0]],
            false,
            0.7,
            45.0,
        )
        .unwrap();
        assert_outward_ccw(&sweep, "sweep");

        // CSG Difference: 2x2x0.5 plate minus center cylinder -> center ray misses!
        let mut s = SceneDocument::default();
        s.objects.push(SceneObject {
            id: "plate_hole".into(),
            geometry: GeometrySpec::Csg {
                op: CsgOp::Difference,
                left: Box::new(CsgOperand {
                    geometry: GeometrySpec::Box {
                        size: [2.0, 0.5, 2.0],
                    },
                    transform: Default::default(),
                }),
                right: Box::new(CsgOperand {
                    geometry: GeometrySpec::Cylinder {
                        radius_top: 0.4,
                        radius_bottom: 0.4,
                        height: 1.0,
                        segments: 24,
                    },
                    transform: Default::default(),
                }),
            },
            ..Default::default()
        });
        let objects = resolve_scene_objects(&s, None).unwrap();
        assert_outward_ccw(&objects[0].local_mesh, "csg_difference");
        let bvh = build_world_bvh(&objects, &BTreeMap::new());
        // Ray along +Y straight through center hole (0, -2, 0) must miss!
        assert!(bvh.intersect_closest([0.0, -2.0, 0.0], [0.0, 1.0, 0.0], 0.01, 10.0).is_none());
        // Ray along +Y at rim (0.7, -2, 0) must hit!
        assert!(bvh.intersect_closest([0.7, -2.0, 0.0], [0.0, 1.0, 0.0], 0.01, 10.0).is_some());
    }

    fn build_minimal_ttf_with_hole() -> Vec<u8> {
        // Minimal valid TrueType SFNT with glyph 'O' having outer CCW contour & inner CW contour hole
        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();

        // head (54 bytes): version 1.0, unitsPerEm=1000, indexToLocFormat=1 (long)
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        head[12..16].copy_from_slice(&0x5F0F3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[36..38].copy_from_slice(&0i16.to_be_bytes()); // xMin
        head[38..40].copy_from_slice(&0i16.to_be_bytes()); // yMin
        head[40..42].copy_from_slice(&800i16.to_be_bytes()); // xMax
        head[42..44].copy_from_slice(&800i16.to_be_bytes()); // yMax
        head[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat = 1 (u32)
        tables.push((b"head", head));

        // hhea (36 bytes): numberOfHMetrics = 2
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
        hhea[34..36].copy_from_slice(&2u16.to_be_bytes()); // numberOfHMetrics
        tables.push((b"hhea", hhea));

        // maxp (32 bytes): version 1.0, numGlyphs = 2 (.notdef + 'O')
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        maxp[4..6].copy_from_slice(&2u16.to_be_bytes());
        tables.push((b"maxp", maxp));

        // hmtx: 2 metrics (advance=900, lsb=0)
        let mut hmtx = Vec::new();
        for _ in 0..2 {
            hmtx.extend_from_slice(&900u16.to_be_bytes());
            hmtx.extend_from_slice(&0i16.to_be_bytes());
        }
        tables.push((b"hmtx", hmtx));

        // cmap: Format 4 subtable mapping 'O' (79) -> glyph 1
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes()); // version
        cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
        cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID (Windows)
        cmap.extend_from_slice(&1u16.to_be_bytes()); // encodingID (Unicode BMP)
        cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
        let seg_count_x2 = 4u16; // 2 segments: 'O' + 0xFFFF sentinel
        let length = 14 + 2 + seg_count_x2 * 4;
        cmap.extend_from_slice(&4u16.to_be_bytes()); // format 4
        cmap.extend_from_slice(&length.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes()); // language
        cmap.extend_from_slice(&seg_count_x2.to_be_bytes());
        cmap.extend_from_slice(&4u16.to_be_bytes()); // searchRange
        cmap.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
        cmap.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
        // endCode: 79 ('O'), 0xFFFF
        cmap.extend_from_slice(&79u16.to_be_bytes());
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
        // startCode: 79 ('O'), 0xFFFF
        cmap.extend_from_slice(&79u16.to_be_bytes());
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        // idDelta: (1 - 79) mod 65536 = -78, +1 for 0xFFFF
        cmap.extend_from_slice(&(-78i16).to_be_bytes());
        cmap.extend_from_slice(&1i16.to_be_bytes());
        // idRangeOffset: 0, 0
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes());
        tables.push((b"cmap", cmap));

        // glyf: glyph 0 (empty), glyph 1 ('O' square with inner hole)
        let mut g1 = Vec::new();
        g1.extend_from_slice(&2i16.to_be_bytes()); // numberOfContours = 2
        g1.extend_from_slice(&0i16.to_be_bytes()); // xMin
        g1.extend_from_slice(&0i16.to_be_bytes()); // yMin
        g1.extend_from_slice(&800i16.to_be_bytes()); // xMax
        g1.extend_from_slice(&800i16.to_be_bytes()); // yMax
        g1.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3
        g1.extend_from_slice(&7u16.to_be_bytes()); // endPtsOfContours[1] = 7
        g1.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
        // 8 points all on-curve (flag 0x01)
        for _ in 0..8 {
            g1.push(0x01);
        }
        // Absolute deltas (16-bit signed or short; flag 0x01 has no short bits so i16 big endian deltas!)
        let pts = [
            (0i16, 0i16), (800, 0), (800, 800), (0, 800),
            (200, 200), (200, 600), (600, 600), (600, 200),
        ];
        let mut prev_x = 0i16;
        for &(x, _) in &pts {
            g1.extend_from_slice(&(x - prev_x).to_be_bytes());
            prev_x = x;
        }
        let mut prev_y = 0i16;
        for &(_, y) in &pts {
            g1.extend_from_slice(&(y - prev_y).to_be_bytes());
            prev_y = y;
        }
        while g1.len() % 4 != 0 {
            g1.push(0);
        }

        let g1_len = g1.len() as u32;
        tables.push((b"glyf", g1));

        // loca (long format, 3 u32 offsets: 0, 0, g1_len)
        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&g1_len.to_be_bytes());
        tables.push((b"loca", loca));

        tables.sort_by_key(|(tag, _)| *tag);
        let num_tables = tables.len() as u16;
        let header_size = 12 + tables.len() * 16;
        let mut sfnt = Vec::new();
        sfnt.extend_from_slice(&0x00010000u32.to_be_bytes());
        sfnt.extend_from_slice(&num_tables.to_be_bytes());
        sfnt.extend_from_slice(&64u16.to_be_bytes()); // searchRange
        sfnt.extend_from_slice(&2u16.to_be_bytes()); // entrySelector
        sfnt.extend_from_slice(&((num_tables * 16).saturating_sub(64)).to_be_bytes());

        let mut offset = header_size;
        let mut body = Vec::new();
        for (tag, mut data) in tables {
            while data.len() % 4 != 0 {
                data.push(0);
            }
            sfnt.extend_from_slice(tag);
            sfnt.extend_from_slice(&0u32.to_be_bytes()); // checkSum
            sfnt.extend_from_slice(&(offset as u32).to_be_bytes());
            sfnt.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += data.len();
            body.extend_from_slice(&data);
        }
        sfnt.extend_from_slice(&body);
        sfnt
    }

    #[test]
    fn text3d_with_font_fixture_carves_real_glyph_hole() {
        let dir = tempfile::tempdir().unwrap();
        let font_path = dir.path().join("test_o.ttf");
        std::fs::write(&font_path, build_minimal_ttf_with_hole()).unwrap();

        let mesh = build_text3d(
            "O",
            Some(font_path.to_str().unwrap()),
            None,
            1.0,
            0.3,
            0.0,
            4,
            0.05,
        )
        .unwrap();
        assert_outward_ccw(&mesh, "text3d_O");

        let mut s = SceneDocument::default();
        s.objects.push(SceneObject {
            id: "letter".into(),
            geometry: GeometrySpec::Text3D {
                text: "O".into(),
                font_path: Some(font_path.to_str().unwrap().to_string()),
                font_family: None,
                size_m: 1.0,
                depth: 0.3,
                bevel_size: 0.0,
                curve_steps: 4,
                letter_spacing: 0.05,
            },
            ..Default::default()
        });
        let objs = resolve_scene_objects(&s, None).unwrap();
        let bvh = build_world_bvh(&objs, &BTreeMap::new());
        // Ray through center hole of 'O' must pass clear through!
        assert!(bvh.intersect_closest([0.0, 0.0, 2.0], [0.0, 0.0, -1.0], 0.01, 10.0).is_none());
        // Ray through side stroke of 'O' must hit!
        assert!(bvh.intersect_closest([-0.3, 0.0, 2.0], [0.0, 0.0, -1.0], 0.01, 10.0).is_some());
    }

    #[test]
    fn radial_array_expands_into_instanced_group() {
        let mut s = SceneDocument::default();
        s.objects.push(SceneObject {
            id: "pillar".into(),
            geometry: GeometrySpec::Cylinder {
                radius_top: 0.1,
                radius_bottom: 0.1,
                height: 1.0,
                segments: 12,
            },
            array_pattern: Some(ArrayPatternSpec::Radial {
                count: 6,
                radius: 2.0,
                axis: AlignAxis::Y,
                angle_deg: 360.0,
                align_to_center: true,
            }),
            ..Default::default()
        });
        let objs = resolve_scene_objects(&s, None).unwrap();
        assert_eq!(objs.len(), 6);
        assert_eq!(objs[0].id, "pillar");
        assert_eq!(objs[5].id, "pillar#inst5");
        assert!(objs.iter().all(|o| o.instance_group_id.as_deref() == Some("pillar")));
    }
}
