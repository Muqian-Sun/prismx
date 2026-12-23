use parry3d::math::{Pose, Rot3, Vec3};
use parry3d::shape::SharedShape;
use prismx_geom::ResolvedObject;
use prismx_ir::{GeometrySpec, TransformSpec};

const UNIFORM_EPS: f32 = 1e-4;
const PLANE_HALF_THICKNESS: f32 = 0.0005;

pub struct PhysicsShapeEntry {
    pub shape: SharedShape,
    /// Optional closed convex-hull surrogate used for deep penetration checks when TriMesh-TriMesh reports None.
    pub convex_fallback: Option<SharedShape>,
    pub pose: Pose,
}

pub fn to_parry_pose(transform: &TransformSpec) -> Pose {
    let p = transform.position;
    let q = transform.rotation_quat().to_array();
    Pose::from_parts(Vec3::new(p[0], p[1], p[2]), Rot3::from_xyzw(q[0], q[1], q[2], q[3]))
}

pub fn build_physics_shape(obj: &ResolvedObject) -> PhysicsShapeEntry {
    let s = obj.transform.scale;
    let uniform_scale = (s[0] - s[1]).abs() < UNIFORM_EPS && (s[1] - s[2]).abs() < UNIFORM_EPS;
    let pose = to_parry_pose(&obj.transform);

    let (shape, convex_fallback) = match &obj.geometry {
        GeometrySpec::Box { size } => (
            SharedShape::cuboid(
                (size[0] * s[0] * 0.5).max(1e-5),
                (size[1] * s[1] * 0.5).max(1e-5),
                (size[2] * s[2] * 0.5).max(1e-5),
            ),
            None,
        ),
        GeometrySpec::Plane { width, depth } => {
            // Compound shifts thin cuboid down by PLANE_HALF_THICKNESS so top face is exact local y=0.0.
            let slab = SharedShape::cuboid(
                (width * s[0] * 0.5).max(1e-5),
                PLANE_HALF_THICKNESS,
                (depth * s[2] * 0.5).max(1e-5),
            );
            let compound = SharedShape::compound(vec![(
                Pose::translation(0.0, -PLANE_HALF_THICKNESS, 0.0),
                slab,
            )]);
            (compound, None)
        }
        GeometrySpec::Sphere { radius, .. } if uniform_scale => {
            (SharedShape::ball((radius * s[0]).max(1e-5)), None)
        }
        GeometrySpec::Cylinder {
            radius_top,
            radius_bottom,
            height,
            ..
        } if uniform_scale && (radius_top - radius_bottom).abs() < 1e-4 => (
            SharedShape::cylinder((height * s[0] * 0.5).max(1e-5), (radius_bottom * s[0]).max(1e-5)),
            None,
        ),
        GeometrySpec::Cone { radius, height, .. } if uniform_scale => (
            SharedShape::cone((height * s[0] * 0.5).max(1e-5), (radius * s[0]).max(1e-5)),
            None,
        ),
        _ => build_trimesh_shape(obj),
    };

    PhysicsShapeEntry {
        shape,
        convex_fallback,
        pose,
    }
}

fn build_trimesh_shape(obj: &ResolvedObject) -> (SharedShape, Option<SharedShape>) {
    let s = obj.transform.scale;
    let verts: Vec<Vec3> = obj
        .local_mesh
        .positions
        .iter()
        .map(|p| Vec3::new(p[0] * s[0], p[1] * s[1], p[2] * s[2]))
        .collect();
    let indices = obj.local_mesh.indices.clone();

    let convex = if verts.len() >= 4 && verts.len() <= 20_000 {
        SharedShape::convex_hull(&verts)
    } else {
        None
    };

    let primary = SharedShape::trimesh(verts, indices).unwrap_or_else(|_| {
        let sz = obj.local_mesh.local_aabb.size();
        SharedShape::cuboid(
            (sz[0] * s[0] * 0.5).max(1e-4),
            (sz[1] * s[1] * 0.5).max(1e-4),
            (sz[2] * s[2] * 0.5).max(1e-4),
        )
    });
    (primary, convex)
}
