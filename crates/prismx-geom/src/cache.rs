use crate::env_map::EnvMap;
use crate::loader::LoadedAsset;
use prismx_ir::UpAxis;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AssetKey {
    canonical_path: PathBuf,
    modified_ns: u128,
    node_filter: Option<String>,
    up_axis: UpAxis,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct EnvKey {
    canonical_path: PathBuf,
    modified_ns: u128,
}

fn file_key_parts(path: &str) -> (PathBuf, u128) {
    let pb = PathBuf::from(path);
    let canon = fs::canonicalize(&pb).unwrap_or(pb);
    let mtime = fs::metadata(&canon)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    (canon, mtime)
}

#[derive(Default)]
pub struct SessionAssetCache {
    assets: HashMap<AssetKey, Arc<LoadedAsset>>,
    envs: HashMap<EnvKey, Arc<EnvMap>>,
}

impl SessionAssetCache {
    pub fn get_asset(
        &self,
        path: &str,
        node_filter: Option<&str>,
        up_axis: UpAxis,
    ) -> Option<Arc<LoadedAsset>> {
        let (canonical_path, modified_ns) = file_key_parts(path);
        let key = AssetKey {
            canonical_path,
            modified_ns,
            node_filter: node_filter.map(str::to_string),
            up_axis,
        };
        self.assets.get(&key).cloned()
    }

    pub fn insert_asset(
        &mut self,
        path: &str,
        node_filter: Option<&str>,
        up_axis: UpAxis,
        asset: Arc<LoadedAsset>,
    ) {
        let (canonical_path, modified_ns) = file_key_parts(path);
        let key = AssetKey {
            canonical_path,
            modified_ns,
            node_filter: node_filter.map(str::to_string),
            up_axis,
        };
        self.assets.insert(key, asset);
    }

    pub fn get_env(&self, path: &str) -> Option<Arc<EnvMap>> {
        let (canonical_path, modified_ns) = file_key_parts(path);
        self.envs
            .get(&EnvKey {
                canonical_path,
                modified_ns,
            })
            .cloned()
    }

    pub fn insert_env(&mut self, path: &str, env: Arc<EnvMap>) {
        let (canonical_path, modified_ns) = file_key_parts(path);
        self.envs.insert(
            EnvKey {
                canonical_path,
                modified_ns,
            },
            env,
        );
    }

    pub fn len(&self) -> usize {
        self.assets.len() + self.envs.len()
    }
}
