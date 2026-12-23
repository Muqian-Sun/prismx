use glam::Vec3A;
use obvhs::bvh2::builder::build_bvh2_from_tris;
use obvhs::bvh2::Bvh2;
use obvhs::ray::{Ray, RayHit};
use obvhs::triangle::Triangle;
use obvhs::BvhBuildParams;
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
pub struct WorldTri {
    pub object_idx: u32,
    pub material_idx: u32,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub p2: [f32; 3],
    pub n0: [f32; 3],
    pub n1: [f32; 3],
    pub n2: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
}

#[derive(Debug, Clone, Copy)]
pub struct RayHitInfo {
    pub t: f32,
    pub tri_idx: usize,
    pub object_idx: u32,
    pub material_idx: u32,
    pub u: f32,
    pub v: f32,
    pub geom_normal: [f32; 3],
    pub shading_normal: [f32; 3],
    pub uv: [f32; 2],
}

pub struct SceneBvh {
    pub bvh2: Bvh2,
    pub obvhs_tris: Vec<Triangle>,
    pub tris: Vec<WorldTri>,
}

impl SceneBvh {
    pub fn build(tris: Vec<WorldTri>) -> Self {
        if tris.is_empty() {
            return Self {
                bvh2: Bvh2::default(),
                obvhs_tris: Vec::new(),
                tris,
            };
        }
        let obvhs_tris: Vec<Triangle> = tris
            .iter()
            .map(|t| Triangle {
                v0: Vec3A::from_array(t.p0),
                v1: Vec3A::from_array(t.p1),
                v2: Vec3A::from_array(t.p2),
            })
            .collect();
        let mut build_time = Duration::default();
        let bvh2 = build_bvh2_from_tris(&obvhs_tris, BvhBuildParams::medium_build(), &mut build_time);
        Self {
            bvh2,
            obvhs_tris,
            tris,
        }
    }

    pub fn intersect_closest(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        tmin: f32,
        tmax: f32,
    ) -> Option<RayHitInfo> {
        if self.tris.is_empty() {
            return None;
        }
        let ray = Ray::new(Vec3A::from_array(origin), Vec3A::from_array(dir), tmin, tmax);
        let mut hit = RayHit::none();
        let hit_found = self.bvh2.ray_traverse(ray, &mut hit, |r, prim_slot| {
            let tri_idx = self.bvh2.primitive_indices[prim_slot] as usize;
            self.obvhs_tris[tri_idx].intersect(r)
        });
        if !hit_found || hit.primitive_id == u32::MAX {
            return None;
        }

        let tri_idx = self.bvh2.primitive_indices[hit.primitive_id as usize] as usize;
        let tri = &self.tris[tri_idx];
        let (u, v) = barycentric_uv(origin, dir, tri.p0, tri.p1, tri.p2);
        let w = (1.0 - u - v).max(0.0);

        let e1 = glam::Vec3::from_array(tri.p1) - glam::Vec3::from_array(tri.p0);
        let e2 = glam::Vec3::from_array(tri.p2) - glam::Vec3::from_array(tri.p0);
        let geom_n = e1.cross(e2).normalize_or_zero();

        let sn = (glam::Vec3::from_array(tri.n0) * w
            + glam::Vec3::from_array(tri.n1) * u
            + glam::Vec3::from_array(tri.n2) * v)
            .normalize_or_zero();
        let shading_normal = if sn.length_squared() > 1e-8 {
            sn.to_array()
        } else {
            geom_n.to_array()
        };

        let uv = [
            tri.uv0[0] * w + tri.uv1[0] * u + tri.uv2[0] * v,
            tri.uv0[1] * w + tri.uv1[1] * u + tri.uv2[1] * v,
        ];

        Some(RayHitInfo {
            t: hit.t,
            tri_idx,
            object_idx: tri.object_idx,
            material_idx: tri.material_idx,
            u,
            v,
            geom_normal: geom_n.to_array(),
            shading_normal,
            uv,
        })
    }

    pub fn intersect_any(&self, origin: [f32; 3], dir: [f32; 3], tmin: f32, tmax: f32) -> bool {
        if self.tris.is_empty() {
            return false;
        }
        let ray = Ray::new(Vec3A::from_array(origin), Vec3A::from_array(dir), tmin, tmax);
        let missed = self.bvh2.ray_traverse_miss(ray, |r, prim_slot| {
            let tri_idx = self.bvh2.primitive_indices[prim_slot] as usize;
            self.obvhs_tris[tri_idx].intersect(r)
        });
        !missed
    }

    /// Returns closest hit distance `t` per hit object along the ray (sorted front-to-back).
    pub fn trace_all_objects(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        tmin: f32,
        tmax: f32,
    ) -> Vec<(u32, f32)> {
        if self.tris.is_empty() {
            return Vec::new();
        }
        let ray = Ray::new(Vec3A::from_array(origin), Vec3A::from_array(dir), tmin, tmax);
        let mut closest_per_obj: BTreeMap<u32, f32> = BTreeMap::new();
        self.bvh2.ray_traverse_anyhit(ray, |r, prim_slot| {
            let tri_idx = self.bvh2.primitive_indices[prim_slot] as usize;
            let t = self.obvhs_tris[tri_idx].intersect(r);
            if t < r.tmax {
                let obj_idx = self.tris[tri_idx].object_idx;
                closest_per_obj
                    .entry(obj_idx)
                    .and_modify(|prev| *prev = prev.min(t))
                    .or_insert(t);
            }
        });
        let mut hits: Vec<(u32, f32)> = closest_per_obj.into_iter().collect();
        hits.sort_by(|a, b| a.1.total_cmp(&b.1));
        hits
    }
}

fn barycentric_uv(
    origin: [f32; 3],
    dir: [f32; 3],
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) -> (f32, f32) {
    let o = glam::Vec3::from_array(origin);
    let d = glam::Vec3::from_array(dir);
    let v0 = glam::Vec3::from_array(p0);
    let e1 = glam::Vec3::from_array(p1) - v0;
    let e2 = glam::Vec3::from_array(p2) - v0;
    let h = d.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return (0.0, 0.0);
    }
    let f = 1.0 / a;
    let s = o - v0;
    let u = (f * s.dot(h)).clamp(0.0, 1.0);
    let q = s.cross(e1);
    let v = (f * d.dot(q)).clamp(0.0, 1.0 - u);
    (u, v)
}
