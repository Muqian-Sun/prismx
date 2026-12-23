pub mod bvh;
pub mod cache;
pub mod csg;
pub mod env_map;
pub mod loader;
pub mod primitives;
pub mod procedural;
pub mod resolve;

pub use bvh::{RayHitInfo, SceneBvh, WorldTri};
pub use cache::SessionAssetCache;
pub use csg::build_csg;
pub use env_map::{load_env_map, EnvMap};
pub use loader::{
    evaluate_asset_mesh, inspect_asset, load_asset_meshes, AssetInspectReport, LoadedAsset,
    LoadedMaterial, LoadedTexture,
};
pub use primitives::{
    build_geometry_mesh, build_primitive_mesh, compute_aabb, ensure_normals, filter_degenerate_tris,
    transform_mesh, Aabb3, TriangleMesh,
};
pub use resolve::{build_world_bvh, resolve_scene_objects, ResolvedObject};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum GeomError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("glTF load error: {0}")]
    Gltf(#[from] gltf::Error),
    #[error("OBJ load error: {0}")]
    Obj(#[from] tobj::LoadError),
    #[error("image load error: {0}")]
    Image(#[from] image::ImageError),
    #[error("EXR load error: {0}")]
    Exr(#[from] exr::error::Error),
    #[error("unsupported or empty asset: {0}")]
    InvalidAsset(String),
}
