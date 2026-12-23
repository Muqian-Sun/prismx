use crate::cache::SessionAssetCache;
use crate::primitives::{compute_aabb, transform_mesh, TriangleMesh};
use crate::GeomError;
use glam::{Mat3, Mat4, Quat, Vec3};
use gltf::animation::Interpolation;
use prismx_ir::{GeometrySpec, UpAxis};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct LoadedTexture {
    pub width: u32,
    pub height: u32,
    /// Straight RGBA8 pixels (sRGB)
    pub rgba8: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct LoadedMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub ior: f32,
    pub transmission: f32,
    pub base_color_texture: Option<LoadedTexture>,
}

#[derive(Debug, Clone)]
pub struct RiggedNode {
    pub children: Vec<usize>,
    pub base_t: [f32; 3],
    pub base_r: [f32; 4],
    pub base_s: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct RiggedSkin {
    pub joints: Vec<usize>,
    pub inverse_bind_matrices: Vec<Mat4>,
}

#[derive(Debug, Clone)]
pub enum AnimValues {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<[f32; 3]>),
    MorphWeights(Vec<Vec<f32>>),
}

#[derive(Debug, Clone)]
pub struct AnimChannel {
    pub node_index: usize,
    pub interpolation: Interpolation,
    pub inputs: Vec<f32>,
    pub values: AnimValues,
}

#[derive(Debug, Clone)]
pub struct GltfAnimClip {
    pub name: String,
    pub duration_s: f32,
    pub channels: Vec<AnimChannel>,
}

#[derive(Debug, Clone)]
pub struct SkinnedPrimitive {
    pub node_index: usize,
    pub skin_index: Option<usize>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<[u32; 3]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub morph_pos_deltas: Vec<Vec<[f32; 3]>>,
    pub default_morph_weights: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct AnimatedGltfData {
    pub up_axis: UpAxis,
    pub nodes: Vec<RiggedNode>,
    pub root_nodes: Vec<usize>,
    pub skins: Vec<RiggedSkin>,
    pub clips: Vec<GltfAnimClip>,
    pub primitives: Vec<SkinnedPrimitive>,
}

#[derive(Debug, Clone)]
pub struct LoadedAsset {
    pub format: String,
    pub mesh: TriangleMesh,
    pub default_material: Option<LoadedMaterial>,
    pub node_names: Vec<String>,
    pub material_names: Vec<String>,
    pub has_textures: bool,
    pub animated: Option<Arc<AnimatedGltfData>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetInspectReport {
    pub path: String,
    pub format: String,
    pub size_m: [f32; 3],
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub node_names: Vec<String>,
    pub material_names: Vec<String>,
    pub has_textures: bool,
}

pub fn load_asset_meshes(
    spec: &GeometrySpec,
    cache: Option<&mut SessionAssetCache>,
) -> Result<Arc<LoadedAsset>, GeomError> {
    let (path_str, node_filter, up_axis, is_gltf) = match spec {
        GeometrySpec::Gltf {
            path,
            node,
            up_axis,
        } => (path.as_str(), node.as_deref(), *up_axis, true),
        GeometrySpec::Obj { path, up_axis } => (path.as_str(), None, *up_axis, false),
        _ => {
            return Err(GeomError::InvalidAsset(
                "load_asset_meshes called on non-asset geometry".into(),
            ))
        }
    };

    if let Some(c) = cache.as_ref() {
        if let Some(hit) = c.get_asset(path_str, node_filter, up_axis) {
            return Ok(hit);
        }
    }

    let asset = if is_gltf {
        load_gltf_uncached(Path::new(path_str), node_filter, up_axis)?
    } else {
        load_obj_uncached(Path::new(path_str), up_axis)?
    };
    let arc = Arc::new(asset);

    if let Some(c) = cache {
        c.insert_asset(path_str, node_filter, up_axis, Arc::clone(&arc));
    }
    Ok(arc)
}

pub fn inspect_asset(path: &str, up_axis: UpAxis) -> Result<AssetInspectReport, GeomError> {
    let p = Path::new(path);
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let asset = match ext.as_str() {
        "glb" | "gltf" => load_gltf_uncached(p, None, up_axis)?,
        "obj" => load_obj_uncached(p, up_axis)?,
        _ => {
            return Err(GeomError::InvalidAsset(format!(
                "unsupported asset extension '{ext}' (expected .glb, .gltf, or .obj)"
            )))
        }
    };

    let aabb = asset.mesh.local_aabb;
    Ok(AssetInspectReport {
        path: path.to_string(),
        format: asset.format,
        size_m: aabb.size(),
        aabb_min: aabb.min,
        aabb_max: aabb.max,
        triangle_count: asset.mesh.indices.len(),
        vertex_count: asset.mesh.positions.len(),
        node_names: asset.node_names,
        material_names: asset.material_names,
        has_textures: asset.has_textures,
    })
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> LoadedTexture {
    let px_count = (img.width as usize) * (img.height as usize);
    let mut rgba8 = vec![255u8; px_count * 4];
    match img.format {
        gltf::image::Format::R8G8B8A8 => {
            let copy_len = rgba8.len().min(img.pixels.len());
            rgba8[..copy_len].copy_from_slice(&img.pixels[..copy_len]);
        }
        gltf::image::Format::R8G8B8 => {
            for (i, chunk) in img.pixels.chunks_exact(3).take(px_count).enumerate() {
                rgba8[i * 4] = chunk[0];
                rgba8[i * 4 + 1] = chunk[1];
                rgba8[i * 4 + 2] = chunk[2];
            }
        }
        gltf::image::Format::R8G8 => {
            for (i, chunk) in img.pixels.chunks_exact(2).take(px_count).enumerate() {
                rgba8[i * 4] = chunk[0];
                rgba8[i * 4 + 1] = chunk[0];
                rgba8[i * 4 + 2] = chunk[0];
                rgba8[i * 4 + 3] = chunk[1];
            }
        }
        gltf::image::Format::R8 => {
            for (i, &g) in img.pixels.iter().take(px_count).enumerate() {
                rgba8[i * 4] = g;
                rgba8[i * 4 + 1] = g;
                rgba8[i * 4 + 2] = g;
            }
        }
        _ => {}
    }
    LoadedTexture {
        width: img.width,
        height: img.height,
        rgba8,
    }
}

fn up_axis_matrix(up_axis: UpAxis) -> Mat4 {
    match up_axis {
        UpAxis::YUp => Mat4::IDENTITY,
        UpAxis::ZUp => Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
    }
}

fn find_keyframe_span(inputs: &[f32], t: f32) -> (usize, usize, f32, f32) {
    if inputs.len() <= 1 || t <= inputs[0] {
        return (0, 0, 0.0, 0.0);
    }
    let last = inputs.len() - 1;
    if t >= inputs[last] {
        return (last, last, 0.0, 0.0);
    }
    for i in 0..last {
        let t0 = inputs[i];
        let t1 = inputs[i + 1];
        if t >= t0 && t <= t1 {
            let dt = (t1 - t0).max(1e-6);
            return (i, i + 1, ((t - t0) / dt).clamp(0.0, 1.0), dt);
        }
    }
    (last, last, 0.0, 0.0)
}

fn hermite_vec3(v0: Vec3, b0: Vec3, v1: Vec3, a1: Vec3, s: f32, dt: f32) -> Vec3 {
    let s2 = s * s;
    let s3 = s2 * s;
    let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    let h10 = s3 - 2.0 * s2 + s;
    let h01 = -2.0 * s3 + 3.0 * s2;
    let h11 = s3 - s2;
    v0 * h00 + b0 * (dt * h10) + v1 * h01 + a1 * (dt * h11)
}

fn sample_vec3_channel(inputs: &[f32], vals: &[[f32; 3]], interp: Interpolation, t: f32) -> [f32; 3] {
    if inputs.is_empty() || vals.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let (i0, i1, s, dt) = find_keyframe_span(inputs, t);
    match interp {
        Interpolation::Step => vals[i0.min(vals.len() - 1)],
        Interpolation::Linear => {
            let a = Vec3::from_array(vals[i0.min(vals.len() - 1)]);
            let b = Vec3::from_array(vals[i1.min(vals.len() - 1)]);
            a.lerp(b, s).to_array()
        }
        Interpolation::CubicSpline => {
            if vals.len() >= inputs.len() * 3 {
                let v0 = Vec3::from_array(vals[i0 * 3 + 1]);
                let b0 = Vec3::from_array(vals[i0 * 3 + 2]);
                let a1 = Vec3::from_array(vals[i1 * 3]);
                let v1 = Vec3::from_array(vals[i1 * 3 + 1]);
                hermite_vec3(v0, b0, v1, a1, s, dt).to_array()
            } else {
                vals[i0.min(vals.len() - 1)]
            }
        }
    }
}

fn sample_quat_channel(inputs: &[f32], vals: &[[f32; 4]], interp: Interpolation, t: f32) -> [f32; 4] {
    if inputs.is_empty() || vals.is_empty() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (i0, i1, s, dt) = find_keyframe_span(inputs, t);
    match interp {
        Interpolation::Step => Quat::from_array(vals[i0.min(vals.len() - 1)]).normalize().to_array(),
        Interpolation::Linear => {
            let qa = Quat::from_array(vals[i0.min(vals.len() - 1)]).normalize();
            let qb = Quat::from_array(vals[i1.min(vals.len() - 1)]).normalize();
            qa.slerp(qb, s).to_array()
        }
        Interpolation::CubicSpline => {
            if vals.len() >= inputs.len() * 3 {
                let v0 = glam::Vec4::from_array(vals[i0 * 3 + 1]);
                let b0 = glam::Vec4::from_array(vals[i0 * 3 + 2]);
                let a1 = glam::Vec4::from_array(vals[i1 * 3]);
                let v1 = glam::Vec4::from_array(vals[i1 * 3 + 1]);
                let s2 = s * s;
                let s3 = s2 * s;
                let blended = v0 * (2.0 * s3 - 3.0 * s2 + 1.0)
                    + b0 * (dt * (s3 - 2.0 * s2 + s))
                    + v1 * (-2.0 * s3 + 3.0 * s2)
                    + a1 * (dt * (s3 - s2));
                Quat::from_xyzw(blended.x, blended.y, blended.z, blended.w)
                    .normalize()
                    .to_array()
            } else {
                Quat::from_array(vals[i0.min(vals.len() - 1)]).normalize().to_array()
            }
        }
    }
}

pub fn evaluate_asset_mesh(
    asset: &LoadedAsset,
    clip_name: Option<&str>,
    time_s: f32,
    morph_override: &[f32],
) -> TriangleMesh {
    let Some(rig) = &asset.animated else {
        return asset.mesh.clone();
    };

    let n_nodes = rig.nodes.len();
    let mut local_t: Vec<[f32; 3]> = rig.nodes.iter().map(|n| n.base_t).collect();
    let mut local_r: Vec<[f32; 4]> = rig.nodes.iter().map(|n| n.base_r).collect();
    let mut local_s: Vec<[f32; 3]> = rig.nodes.iter().map(|n| n.base_s).collect();
    let mut node_morphs: Vec<Option<Vec<f32>>> = vec![None; n_nodes];

    let chosen_clip = clip_name.and_then(|name| {
        if name.is_empty() {
            rig.clips.first()
        } else {
            rig.clips.iter().find(|c| c.name == name)
        }
    });

    if let Some(clip) = chosen_clip {
        let t = if clip.duration_s > 1e-6 && time_s.is_finite() {
            time_s.clamp(0.0, clip.duration_s)
        } else {
            0.0
        };
        for ch in &clip.channels {
            if ch.node_index >= n_nodes {
                continue;
            }
            match &ch.values {
                AnimValues::Translation(vals) => {
                    local_t[ch.node_index] = sample_vec3_channel(&ch.inputs, vals, ch.interpolation, t);
                }
                AnimValues::Rotation(vals) => {
                    local_r[ch.node_index] = sample_quat_channel(&ch.inputs, vals, ch.interpolation, t);
                }
                AnimValues::Scale(vals) => {
                    local_s[ch.node_index] = sample_vec3_channel(&ch.inputs, vals, ch.interpolation, t);
                }
                AnimValues::MorphWeights(frames) => {
                    if !ch.inputs.is_empty() && !frames.is_empty() {
                        let (i0, i1, s, _) = find_keyframe_span(&ch.inputs, t);
                        let w0 = &frames[i0.min(frames.len() - 1)];
                        let w1 = &frames[i1.min(frames.len() - 1)];
                        let blended: Vec<f32> = w0
                            .iter()
                            .zip(w1.iter())
                            .map(|(&a, &b)| match ch.interpolation {
                                Interpolation::Step => a,
                                _ => a + (b - a) * s,
                            })
                            .collect();
                        node_morphs[ch.node_index] = Some(blended);
                    }
                }
            }
        }
    }

    let mut world_mats = vec![Mat4::IDENTITY; n_nodes];
    let root_xf = up_axis_matrix(rig.up_axis);

    fn eval_node_tree(
        node_idx: usize,
        parent_xf: Mat4,
        nodes: &[RiggedNode],
        local_t: &[[f32; 3]],
        local_r: &[[f32; 4]],
        local_s: &[[f32; 3]],
        world_mats: &mut [Mat4],
    ) {
        let local_m = Mat4::from_scale_rotation_translation(
            Vec3::from_array(local_s[node_idx]),
            Quat::from_array(local_r[node_idx]).normalize(),
            Vec3::from_array(local_t[node_idx]),
        );
        let world_m = parent_xf * local_m;
        world_mats[node_idx] = world_m;
        for &child in &nodes[node_idx].children {
            eval_node_tree(child, world_m, nodes, local_t, local_r, local_s, world_mats);
        }
    }

    for &root in &rig.root_nodes {
        eval_node_tree(
            root,
            root_xf,
            &rig.nodes,
            &local_t,
            &local_r,
            &local_s,
            &mut world_mats,
        );
    }

    let mut all_positions = Vec::new();
    let mut all_normals = Vec::new();
    let mut all_uvs = Vec::new();
    let mut all_indices = Vec::new();

    for prim in &rig.primitives {
        let mut local_pos = prim.positions.clone();
        let active_weights: &[f32] = if !morph_override.is_empty() {
            morph_override
        } else if let Some(ref w) = node_morphs[prim.node_index] {
            w.as_slice()
        } else {
            prim.default_morph_weights.as_slice()
        };

        for (ti, delta_vec) in prim.morph_pos_deltas.iter().enumerate() {
            let w = active_weights.get(ti).copied().unwrap_or(0.0);
            if w.abs() > 1e-6 && delta_vec.len() == local_pos.len() {
                for (v, d) in local_pos.iter_mut().zip(delta_vec.iter()) {
                    v[0] += w * d[0];
                    v[1] += w * d[1];
                    v[2] += w * d[2];
                }
            }
        }

        let base = all_positions.len() as u32;
        if let Some(si) = prim.skin_index.filter(|&i| i < rig.skins.len()) {
            let skin = &rig.skins[si];
            let joint_mats: Vec<Mat4> = skin
                .joints
                .iter()
                .zip(skin.inverse_bind_matrices.iter())
                .map(|(&j_node, &ibm)| {
                    if j_node < world_mats.len() {
                        world_mats[j_node] * ibm
                    } else {
                        Mat4::IDENTITY
                    }
                })
                .collect();

            for v_idx in 0..local_pos.len() {
                let p = Vec3::from_array(local_pos[v_idx]);
                let n = Vec3::from_array(prim.normals[v_idx]);
                let j = prim.joints.get(v_idx).copied().unwrap_or([0; 4]);
                let w = prim.weights.get(v_idx).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]);
                let mut skin_mat = Mat4::ZERO;
                let mut w_sum = 0.0f32;
                for lane in 0..4 {
                    if w[lane] > 0.0 && (j[lane] as usize) < joint_mats.len() {
                        skin_mat += joint_mats[j[lane] as usize] * w[lane];
                        w_sum += w[lane];
                    }
                }
                if w_sum <= 1e-6 {
                    skin_mat = world_mats[prim.node_index];
                }
                let p_out = skin_mat.transform_point3(p).to_array();
                let n_mat = Mat3::from_mat4(skin_mat).inverse().transpose();
                let n_out = (n_mat * n).normalize_or_zero().to_array();
                all_positions.push(p_out);
                all_normals.push(n_out);
            }
        } else {
            let m = world_mats[prim.node_index];
            let n_mat = Mat3::from_mat4(m).inverse().transpose();
            for v_idx in 0..local_pos.len() {
                all_positions.push(m.transform_point3(Vec3::from_array(local_pos[v_idx])).to_array());
                all_normals.push((n_mat * Vec3::from_array(prim.normals[v_idx])).normalize_or_zero().to_array());
            }
        }
        all_uvs.extend_from_slice(&prim.uvs);
        for &[i0, i1, i2] in &prim.indices {
            all_indices.push([base + i0, base + i1, base + i2]);
        }
    }

    let mut mesh = TriangleMesh::from_raw(all_positions, all_normals, all_uvs, all_indices);
    mesh.local_aabb = compute_aabb(&mesh.positions);
    mesh
}

fn load_gltf_uncached(
    path: &Path,
    node_filter: Option<&str>,
    up_axis: UpAxis,
) -> Result<LoadedAsset, GeomError> {
    let (doc, buffers, images) = gltf::import(path)?;

    let mut node_names = Vec::new();
    let mut nodes: Vec<RiggedNode> = doc
        .nodes()
        .map(|n| {
            if let Some(name) = n.name() {
                node_names.push(name.to_string());
            }
            let (t, r, s) = n.transform().decomposed();
            RiggedNode {
                children: n.children().map(|c| c.index()).collect(),
                base_t: t,
                base_r: r,
                base_s: s,
            }
        })
        .collect();

    let mut material_names = Vec::new();
    for m in doc.materials() {
        material_names.push(m.name().unwrap_or("<unnamed>").to_string());
    }

    let skins: Vec<RiggedSkin> = doc
        .skins()
        .map(|skin| {
            let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
            let ibms: Vec<Mat4> = skin
                .reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()))
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            RiggedSkin {
                joints,
                inverse_bind_matrices: ibms,
            }
        })
        .collect();

    let clips: Vec<GltfAnimClip> = doc
        .animations()
        .map(|anim| {
            let mut duration_s = 0.0f32;
            let mut channels = Vec::new();
            for ch in anim.channels() {
                let reader = ch.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
                let Some(inputs_it) = reader.read_inputs() else {
                    continue;
                };
                let inputs: Vec<f32> = inputs_it.collect();
                if let Some(&max_t) = inputs.iter().max_by(|a, b| a.total_cmp(b)) {
                    duration_s = duration_s.max(max_t);
                }
                let Some(outputs) = reader.read_outputs() else {
                    continue;
                };
                use gltf::animation::util::ReadOutputs;
                let values = match outputs {
                    ReadOutputs::Translations(it) => AnimValues::Translation(it.collect()),
                    ReadOutputs::Rotations(rot) => AnimValues::Rotation(rot.into_f32().collect()),
                    ReadOutputs::Scales(it) => AnimValues::Scale(it.collect()),
                    ReadOutputs::MorphTargetWeights(mw) => {
                        let flat: Vec<f32> = mw.into_f32().collect();
                        let key_count = match ch.sampler().interpolation() {
                            Interpolation::CubicSpline => inputs.len().max(1) * 3,
                            _ => inputs.len().max(1),
                        };
                        let stride = (flat.len() / key_count).max(1);
                        let frames: Vec<Vec<f32>> = flat.chunks(stride).map(|c| c.to_vec()).collect();
                        AnimValues::MorphWeights(frames)
                    }
                };
                channels.push(AnimChannel {
                    node_index: ch.target().node().index(),
                    interpolation: ch.sampler().interpolation(),
                    inputs,
                    values,
                });
            }
            GltfAnimClip {
                name: anim.name().unwrap_or("clip").to_string(),
                duration_s,
                channels,
            }
        })
        .collect();

    let mut root_nodes = Vec::new();
    let mut primitives = Vec::new();
    let mut default_material = None;

    fn collect_primitives(
        node: &gltf::Node<'_>,
        node_filter: Option<&str>,
        matched_filter: bool,
        buffers: &[gltf::buffer::Data],
        images: &[gltf::image::Data],
        primitives: &mut Vec<SkinnedPrimitive>,
        default_material: &mut Option<LoadedMaterial>,
    ) {
        let is_match = matched_filter || node_filter.is_none() || node.name() == node_filter;
        if is_match {
            if let Some(mesh) = node.mesh() {
                let default_morph_weights: Vec<f32> = node
                    .weights()
                    .or_else(|| mesh.weights())
                    .map(|w| w.to_vec())
                    .unwrap_or_default();
                let skin_index = node.skin().map(|s| s.index());

                for prim in mesh.primitives() {
                    if prim.mode() != gltf::mesh::Mode::Triangles {
                        continue;
                    }
                    let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
                    let Some(pos_iter) = reader.read_positions() else {
                        continue;
                    };
                    let local_positions: Vec<[f32; 3]> = pos_iter.collect();
                    if local_positions.is_empty() {
                        continue;
                    }
                    let local_normals: Vec<[f32; 3]> = reader
                        .read_normals()
                        .map(|it| it.collect())
                        .unwrap_or_default();
                    let local_uvs: Vec<[f32; 2]> = reader
                        .read_tex_coords(0)
                        .map(|tc| tc.into_f32().collect())
                        .unwrap_or_default();
                    let raw_indices: Vec<u32> = match reader.read_indices() {
                        Some(idx) => idx.into_u32().collect(),
                        None => (0..local_positions.len() as u32).collect(),
                    };
                    let mut local_tris = Vec::with_capacity(raw_indices.len() / 3);
                    for tri in raw_indices.chunks_exact(3) {
                        local_tris.push([tri[0], tri[1], tri[2]]);
                    }
                    if local_tris.is_empty() {
                        continue;
                    }

                    let joints: Vec<[u16; 4]> = reader
                        .read_joints(0)
                        .map(|j| j.into_u16().collect())
                        .unwrap_or_default();
                    let weights: Vec<[f32; 4]> = reader
                        .read_weights(0)
                        .map(|w| w.into_f32().collect())
                        .unwrap_or_default();
                    let morph_pos_deltas: Vec<Vec<[f32; 3]>> = reader
                        .read_morph_targets()
                        .filter_map(|(pos_opt, _, _)| pos_opt.map(|it| it.collect()))
                        .collect();

                    let clean_base = TriangleMesh::from_raw(
                        local_positions,
                        local_normals,
                        local_uvs,
                        local_tris,
                    );

                    primitives.push(SkinnedPrimitive {
                        node_index: node.index(),
                        skin_index,
                        positions: clean_base.positions,
                        normals: clean_base.normals,
                        uvs: clean_base.uvs,
                        indices: clean_base.indices,
                        joints,
                        weights,
                        morph_pos_deltas,
                        default_morph_weights: default_morph_weights.clone(),
                    });

                    if default_material.is_none() {
                        let mat = prim.material();
                        let pbr = mat.pbr_metallic_roughness();
                        let tex = pbr
                            .base_color_texture()
                            .and_then(|info| images.get(info.texture().source().index()))
                            .map(gltf_image_to_rgba);
                        *default_material = Some(LoadedMaterial {
                            base_color: pbr.base_color_factor(),
                            metallic: pbr.metallic_factor(),
                            roughness: pbr.roughness_factor(),
                            emissive: mat.emissive_factor(),
                            ior: mat.ior().unwrap_or(1.5),
                            transmission: mat
                                .transmission()
                                .map(|t| t.transmission_factor())
                                .unwrap_or(0.0),
                            base_color_texture: tex,
                        });
                    }
                }
            }
        }

        for child in node.children() {
            collect_primitives(
                &child,
                node_filter,
                is_match && node_filter.is_some(),
                buffers,
                images,
                primitives,
                default_material,
            );
        }
    }

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            root_nodes.push(node.index());
            collect_primitives(
                &node,
                node_filter,
                false,
                &buffers,
                &images,
                &mut primitives,
                &mut default_material,
            );
        }
    }

    if primitives.is_empty() {
        return Err(GeomError::InvalidAsset(format!(
            "glTF '{}' produced zero triangles (node_filter={:?})",
            path.display(),
            node_filter
        )));
    }

    // Ensure nodes vec covers every root index cleanly
    if nodes.is_empty() {
        nodes.push(RiggedNode {
            children: Vec::new(),
            base_t: [0.0; 3],
            base_r: [0.0, 0.0, 0.0, 1.0],
            base_s: [1.0; 3],
        });
    }

    let animated = Arc::new(AnimatedGltfData {
        up_axis,
        nodes,
        root_nodes,
        skins,
        clips,
        primitives,
    });

    let format = if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("glb"))
    {
        "glb"
    } else {
        "gltf"
    }
    .to_string();

    let mut tmp_asset = LoadedAsset {
        format,
        mesh: TriangleMesh::from_raw(Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        default_material,
        node_names,
        material_names,
        has_textures: !images.is_empty(),
        animated: Some(Arc::clone(&animated)),
    };
    tmp_asset.mesh = evaluate_asset_mesh(&tmp_asset, None, 0.0, &[]);
    Ok(tmp_asset)
}

fn load_obj_uncached(path: &Path, up_axis: UpAxis) -> Result<LoadedAsset, GeomError> {
    let opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let (models, materials_res) = tobj::load_obj(path, &opts)?;
    let mats = materials_res.unwrap_or_default();

    let mut node_names = Vec::new();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for m in &models {
        if !m.name.is_empty() {
            node_names.push(m.name.clone());
        }
        let mesh = &m.mesh;
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let vert_count = mesh.positions.len() / 3;
        let base = positions.len() as u32;
        for chunk in mesh.positions.chunks_exact(3) {
            positions.push([chunk[0], chunk[1], chunk[2]]);
        }
        if mesh.normals.len() == vert_count * 3 {
            for chunk in mesh.normals.chunks_exact(3) {
                normals.push([chunk[0], chunk[1], chunk[2]]);
            }
        } else {
            normals.resize(positions.len(), [0.0, 1.0, 0.0]);
        }
        if mesh.texcoords.len() == vert_count * 2 {
            for chunk in mesh.texcoords.chunks_exact(2) {
                uvs.push([chunk[0], chunk[1]]);
            }
        } else {
            uvs.resize(positions.len(), [0.0, 0.0]);
        }
        for tri in mesh.indices.chunks_exact(3) {
            indices.push([base + tri[0], base + tri[1], base + tri[2]]);
        }
    }

    if indices.is_empty() {
        return Err(GeomError::InvalidAsset(format!(
            "OBJ '{}' produced zero triangles",
            path.display()
        )));
    }

    let mut mesh = TriangleMesh::from_raw(positions, normals, uvs, indices);
    if up_axis == UpAxis::ZUp {
        mesh = transform_mesh(&mesh, up_axis_matrix(UpAxis::ZUp));
    }

    let mut material_names = BTreeSet::new();
    let mut default_material = None;
    for m in mats {
        material_names.insert(m.name.clone());
        if default_material.is_none() {
            if let Some(diffuse) = m.diffuse {
                default_material = Some(LoadedMaterial {
                    base_color: [diffuse[0], diffuse[1], diffuse[2], m.dissolve.unwrap_or(1.0)],
                    metallic: 0.0,
                    roughness: 0.6,
                    emissive: [0.0, 0.0, 0.0],
                    ior: m.optical_density.unwrap_or(1.5).max(1.0),
                    transmission: 0.0,
                    base_color_texture: None,
                });
            }
        }
    }

    Ok(LoadedAsset {
        format: "obj".to_string(),
        mesh,
        default_material,
        node_names,
        material_names: material_names.into_iter().collect(),
        has_textures: false,
        animated: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_skinned_morphed_glb(path: &Path) {
        // 3 vertices forming a vertical strip tri: (0,0,0), (1,0,0), (0,2,0)
        // Joint 0 drives bottom vertices (w=1), Joint 1 drives top vertex (0,2,0)
        // Morph target 0 stretches top vertex +X by +1.5
        let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let joints: [[u16; 4]; 3] = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]];
        let weights: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let morph0: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]];
        let indices: [u16; 3] = [0, 1, 2];
        let ibms: [f32; 32] = [
            1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, -1.0, 0.0, 1.0,
        ];
        let anim_times: [f32; 2] = [0.0, 1.0];
        let anim_trans: [[f32; 3]; 2] = [[0.0, 1.0, 0.0], [0.0, 3.0, 0.0]];

        let mut bin = Vec::new();
        let off_pos = bin.len();
        for p in &positions { for &c in p { bin.extend_from_slice(&c.to_le_bytes()); } }
        let off_jnt = bin.len();
        for j in &joints { for &c in j { bin.extend_from_slice(&c.to_le_bytes()); } }
        while bin.len() % 4 != 0 { bin.push(0); }
        let off_wgt = bin.len();
        for w in &weights { for &c in w { bin.extend_from_slice(&c.to_le_bytes()); } }
        let off_mph = bin.len();
        for d in &morph0 { for &c in d { bin.extend_from_slice(&c.to_le_bytes()); } }
        let off_idx = bin.len();
        for &i in &indices { bin.extend_from_slice(&i.to_le_bytes()); }
        while bin.len() % 4 != 0 { bin.push(0); }
        let off_ibm = bin.len();
        for &f in &ibms { bin.extend_from_slice(&f.to_le_bytes()); }
        let off_at = bin.len();
        for &t in &anim_times { bin.extend_from_slice(&t.to_le_bytes()); }
        let off_av = bin.len();
        for p in &anim_trans { for &c in p { bin.extend_from_slice(&c.to_le_bytes()); } }
        while bin.len() % 4 != 0 { bin.push(0); }

        let gltf_json = format!(
            r#"{{
              "asset":{{"version":"2.0"}},
              "scene":0,
              "scenes":[{{"nodes":[0,1]}}],
              "nodes":[
                {{"name":"SkinnedMesh","mesh":0,"skin":0}},
                {{"name":"RootBone","children":[2]}},
                {{"name":"TipBone","translation":[0.0,1.0,0.0]}}
              ],
              "skins":[{{"joints":[1,2],"inverseBindMatrices":5}}],
              "meshes":[{{"primitives":[{{
                "attributes":{{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}},
                "targets":[{{"POSITION":3}}],
                "indices":4
              }}]}}],
              "animations":[{{
                "name":"stretch",
                "samplers":[{{"input":6,"interpolation":"LINEAR","output":7}}],
                "channels":[{{"sampler":0,"target":{{"node":2,"path":"translation"}}}}]
              }}],
              "buffers":[{{"byteLength":{}}}],
              "bufferViews":[
                {{"buffer":0,"byteOffset":{},"byteLength":36}},
                {{"buffer":0,"byteOffset":{},"byteLength":24}},
                {{"buffer":0,"byteOffset":{},"byteLength":48}},
                {{"buffer":0,"byteOffset":{},"byteLength":36}},
                {{"buffer":0,"byteOffset":{},"byteLength":6}},
                {{"buffer":0,"byteOffset":{},"byteLength":128}},
                {{"buffer":0,"byteOffset":{},"byteLength":8}},
                {{"buffer":0,"byteOffset":{},"byteLength":24}}
              ],
              "accessors":[
                {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,2,0]}},
                {{"bufferView":1,"componentType":5123,"count":3,"type":"VEC4"}},
                {{"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"}},
                {{"bufferView":3,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1.5,0,0]}},
                {{"bufferView":4,"componentType":5123,"count":3,"type":"SCALAR"}},
                {{"bufferView":5,"componentType":5126,"count":2,"type":"MAT4"}},
                {{"bufferView":6,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]}},
                {{"bufferView":7,"componentType":5126,"count":2,"type":"VEC3"}}
              ]
            }}"#,
            bin.len(), off_pos, off_jnt, off_wgt, off_mph, off_idx, off_ibm, off_at, off_av
        );
        let mut jb = gltf_json.into_bytes();
        while jb.len() % 4 != 0 { jb.push(b' '); }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        std::fs::write(path, glb).unwrap();
    }

    #[test]
    fn gltf_skinning_and_morph_targets_deform_over_time() {
        let dir = tempfile::tempdir().unwrap();
        let glb_path = dir.path().join("rigged.glb");
        write_skinned_morphed_glb(&glb_path);

        let asset = load_asset_meshes(
            &GeometrySpec::Gltf {
                path: glb_path.to_string_lossy().into_owned(),
                node: None,
                up_axis: UpAxis::YUp,
            },
            None,
        )
        .unwrap();

        let m_t0 = evaluate_asset_mesh(&asset, Some("stretch"), 0.0, &[0.0]);
        let m_t1 = evaluate_asset_mesh(&asset, Some("stretch"), 1.0, &[1.0]);
        assert!((m_t0.local_aabb.max[1] - 2.0).abs() < 1e-4, "t0 max_y={}", m_t0.local_aabb.max[1]);
        assert!((m_t1.local_aabb.max[1] - 4.0).abs() < 1e-4, "t1 max_y={}", m_t1.local_aabb.max[1]);
        assert!((m_t1.local_aabb.max[0] - 1.5).abs() < 1e-4, "t1 morph max_x={}", m_t1.local_aabb.max[0]);
    }
}
