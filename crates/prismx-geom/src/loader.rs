use crate::cache::SessionAssetCache;
use crate::primitives::{compute_aabb, transform_mesh, TriangleMesh};
use crate::GeomError;
use glam::Mat4;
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
pub struct LoadedAsset {
    pub format: String,
    pub mesh: TriangleMesh,
    pub default_material: Option<LoadedMaterial>,
    pub node_names: Vec<String>,
    pub material_names: Vec<String>,
    pub has_textures: bool,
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

fn append_gltf_node(
    node: &gltf::Node<'_>,
    parent_xf: Mat4,
    node_filter: Option<&str>,
    matched_filter: bool,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    positions: &mut Vec<[f32; 3]>,
    normals: &mut Vec<[f32; 3]>,
    uvs: &mut Vec<[f32; 2]>,
    indices: &mut Vec<[u32; 3]>,
    default_material: &mut Option<LoadedMaterial>,
) {
    let local_xf = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_xf = parent_xf * local_xf;
    let is_match = matched_filter || node_filter.is_none() || node.name() == node_filter;

    if is_match {
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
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

                let tri_mesh = TriangleMesh::from_raw(local_positions, local_normals, local_uvs, local_tris);
                let xformed = transform_mesh(&tri_mesh, world_xf);
                let base = positions.len() as u32;
                positions.extend_from_slice(&xformed.positions);
                normals.extend_from_slice(&xformed.normals);
                uvs.extend_from_slice(&xformed.uvs);
                for [a, b, c] in xformed.indices {
                    indices.push([base + a, base + b, base + c]);
                }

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
        append_gltf_node(
            &child,
            world_xf,
            node_filter,
            is_match && node_filter.is_some(),
            buffers,
            images,
            positions,
            normals,
            uvs,
            indices,
            default_material,
        );
    }
}

fn up_axis_matrix(up_axis: UpAxis) -> Mat4 {
    match up_axis {
        UpAxis::YUp => Mat4::IDENTITY,
        UpAxis::ZUp => Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
    }
}

fn load_gltf_uncached(
    path: &Path,
    node_filter: Option<&str>,
    up_axis: UpAxis,
) -> Result<LoadedAsset, GeomError> {
    let (doc, buffers, images) = gltf::import(path)?;

    let mut node_names = Vec::new();
    for n in doc.nodes() {
        if let Some(name) = n.name() {
            node_names.push(name.to_string());
        }
    }
    let mut material_names = Vec::new();
    for m in doc.materials() {
        material_names.push(m.name().unwrap_or("<unnamed>").to_string());
    }

    let root_xf = up_axis_matrix(up_axis);
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let mut default_material = None;

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            append_gltf_node(
                &node,
                root_xf,
                node_filter,
                false,
                &buffers,
                &images,
                &mut positions,
                &mut normals,
                &mut uvs,
                &mut indices,
                &mut default_material,
            );
        }
    }

    if indices.is_empty() {
        return Err(GeomError::InvalidAsset(format!(
            "glTF '{}' produced zero triangles (node_filter={:?})",
            path.display(),
            node_filter
        )));
    }

    let mut mesh = TriangleMesh::from_raw(positions, normals, uvs, indices);
    mesh.local_aabb = compute_aabb(&mesh.positions);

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

    Ok(LoadedAsset {
        format,
        mesh,
        default_material,
        node_names,
        material_names,
        has_textures: !images.is_empty(),
    })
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
    })
}
