use crate::protocol::Diagnostic;
use crate::scene::{
    EnvironmentSpec, GeometrySpec, LightSpec, ProceduralTextureSpec, SceneDocument,
    SpatialConstraintSpec,
};
use std::collections::HashSet;
use std::path::Path;

fn check_vec3_finite(path: &str, v: [f32; 3], out: &mut Vec<Diagnostic>) {
    if !v.iter().all(|x| x.is_finite()) {
        out.push(Diagnostic::new(
            path,
            "NON_FINITE",
            format!("vector {v:?} contains NaN or Inf"),
        ));
    }
}

pub fn validate_scene(scene: &SceneDocument, check_files: bool) -> Vec<Diagnostic> {
    let mut diags = Vec::new();

    if scene.width == 0 || scene.width > 8192 {
        diags.push(Diagnostic::new(
            "scene.width",
            "INVALID_DIMENSION",
            format!("width {} must be in 1..=8192", scene.width),
        ));
    }
    if scene.height == 0 || scene.height > 8192 {
        diags.push(Diagnostic::new(
            "scene.height",
            "INVALID_DIMENSION",
            format!("height {} must be in 1..=8192", scene.height),
        ));
    }

    // Camera validation
    check_vec3_finite("camera.position", scene.camera.position, &mut diags);
    check_vec3_finite("camera.target", scene.camera.target, &mut diags);
    check_vec3_finite("camera.up", scene.camera.up, &mut diags);
    let cam_dist_sq: f32 = scene
        .camera
        .position
        .iter()
        .zip(scene.camera.target.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    if cam_dist_sq <= 1e-10 {
        diags.push(Diagnostic::new(
            "camera",
            "DEGENERATE_CAMERA",
            "camera.position and camera.target must not coincide",
        ));
    }
    let up_len_sq: f32 = scene.camera.up.iter().map(|x| x * x).sum();
    if up_len_sq <= 1e-8 {
        diags.push(Diagnostic::new(
            "camera.up",
            "DEGENERATE_CAMERA_UP",
            "camera.up vector cannot be zero",
        ));
    }
    if !(scene.camera.fov_y_deg.is_finite()
        && scene.camera.fov_y_deg > 1.0
        && scene.camera.fov_y_deg < 179.0)
    {
        diags.push(Diagnostic::new(
            "camera.fov_y_deg",
            "INVALID_FOV",
            format!("fov_y_deg {} must be in (1, 179)", scene.camera.fov_y_deg),
        ));
    }
    if !(scene.camera.near.is_finite()
        && scene.camera.far.is_finite()
        && scene.camera.near > 0.0
        && scene.camera.far > scene.camera.near)
    {
        diags.push(Diagnostic::new(
            "camera.clip",
            "INVALID_CLIP_PLANES",
            format!(
                "near ({}) must be > 0 and < far ({})",
                scene.camera.near, scene.camera.far
            ),
        ));
    }

    // Environment validation
    if let EnvironmentSpec::Hdri {
        path, intensity, ..
    } = &scene.environment
    {
        if !intensity.is_finite() || *intensity < 0.0 {
            diags.push(Diagnostic::new(
                "environment.intensity",
                "INVALID_INTENSITY",
                "HDRI intensity must be non-negative and finite",
            ));
        }
        if check_files && !Path::new(path).is_file() {
            diags.push(Diagnostic::new(
                "environment.path",
                "FILE_NOT_FOUND",
                format!("HDRI environment file not found: {path}"),
            ));
        }
    }

    // Material validation
    for (mat_id, mat) in &scene.materials {
        let p = format!("materials.{mat_id}");
        if !(mat.metallic.is_finite() && (0.0..=1.0).contains(&mat.metallic)) {
            diags.push(Diagnostic::new(
                format!("{p}.metallic"),
                "OUT_OF_RANGE",
                "metallic must be in [0, 1]",
            ));
        }
        if !(mat.roughness.is_finite() && (0.0..=1.0).contains(&mat.roughness)) {
            diags.push(Diagnostic::new(
                format!("{p}.roughness"),
                "OUT_OF_RANGE",
                "roughness must be in [0, 1]",
            ));
        }
        if !(mat.ior.is_finite() && mat.ior >= 1.0) {
            diags.push(Diagnostic::new(
                format!("{p}.ior"),
                "OUT_OF_RANGE",
                "ior must be >= 1.0",
            ));
        }
        if !(mat.subsurface.is_finite() && (0.0..=1.0).contains(&mat.subsurface)) {
            diags.push(Diagnostic::new(
                format!("{p}.subsurface"),
                "OUT_OF_RANGE",
                "subsurface must be in [0, 1]",
            ));
        }
        if !(mat.sheen.is_finite() && (0.0..=1.0).contains(&mat.sheen)) {
            diags.push(Diagnostic::new(
                format!("{p}.sheen"),
                "OUT_OF_RANGE",
                "sheen must be in [0, 1]",
            ));
        }
        if let Some(ptex) = &mat.procedural_texture {
            match ptex {
                ProceduralTextureSpec::Checker { scale, .. } => {
                    if !scale.is_finite() || *scale <= 0.0 {
                        diags.push(Diagnostic::new(
                            format!("{p}.procedural_texture.scale"),
                            "OUT_OF_RANGE",
                            "procedural checker scale must be > 0",
                        ));
                    }
                }
                ProceduralTextureSpec::Noise { scale, octaves, .. } => {
                    if !scale.is_finite() || *scale <= 0.0 {
                        diags.push(Diagnostic::new(
                            format!("{p}.procedural_texture.scale"),
                            "OUT_OF_RANGE",
                            "procedural noise scale must be > 0",
                        ));
                    }
                    if !(1..=8).contains(octaves) {
                        diags.push(Diagnostic::new(
                            format!("{p}.procedural_texture.octaves"),
                            "OUT_OF_RANGE",
                            "procedural noise octaves must be in 1..=8",
                        ));
                    }
                }
                ProceduralTextureSpec::Gradient { .. } => {}
            }
        }
        if check_files {
            if let Some(tex) = &mat.base_color_texture {
                if !Path::new(tex).is_file() {
                    diags.push(Diagnostic::new(
                        format!("{p}.base_color_texture"),
                        "FILE_NOT_FOUND",
                        format!("texture file not found: {tex}"),
                    ));
                }
            }
        }
    }

    // Lights validation
    for (idx, light) in scene.lights.iter().enumerate() {
        let p = format!("lights[{idx}]");
        match light {
            LightSpec::Directional {
                direction,
                intensity,
                ..
            } => {
                check_vec3_finite(&format!("{p}.direction"), *direction, &mut diags);
                let len_sq: f32 = direction.iter().map(|x| x * x).sum();
                if len_sq <= 1e-8 {
                    diags.push(Diagnostic::new(
                        format!("{p}.direction"),
                        "ZERO_DIRECTION",
                        "directional light direction cannot be zero",
                    ));
                }
                if !intensity.is_finite() || *intensity < 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.intensity"),
                        "INVALID_INTENSITY",
                        "light intensity must be finite and >= 0",
                    ));
                }
            }
            LightSpec::Point {
                position,
                intensity,
                ..
            } => {
                check_vec3_finite(&format!("{p}.position"), *position, &mut diags);
                if !intensity.is_finite() || *intensity < 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.intensity"),
                        "INVALID_INTENSITY",
                        "light intensity must be finite and >= 0",
                    ));
                }
            }
            LightSpec::Spot {
                position,
                target,
                intensity,
                inner_cone_deg,
                outer_cone_deg,
                ..
            } => {
                check_vec3_finite(&format!("{p}.position"), *position, &mut diags);
                check_vec3_finite(&format!("{p}.target"), *target, &mut diags);
                if !intensity.is_finite() || *intensity < 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.intensity"),
                        "INVALID_INTENSITY",
                        "light intensity must be finite and >= 0",
                    ));
                }
                if *inner_cone_deg < 0.0 || *outer_cone_deg <= *inner_cone_deg || *outer_cone_deg >= 90.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.cone"),
                        "INVALID_SPOT_CONE",
                        "spot light requires 0 <= inner_cone_deg < outer_cone_deg < 90",
                    ));
                }
            }
            LightSpec::Area {
                position,
                target,
                width,
                height,
                intensity,
                ..
            } => {
                check_vec3_finite(&format!("{p}.position"), *position, &mut diags);
                check_vec3_finite(&format!("{p}.target"), *target, &mut diags);
                if !width.is_finite() || !height.is_finite() || *width <= 0.0 || *height <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.size"),
                        "INVALID_AREA_SIZE",
                        "area light width and height must be > 0",
                    ));
                }
                if !intensity.is_finite() || *intensity < 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.intensity"),
                        "INVALID_INTENSITY",
                        "light intensity must be finite and >= 0",
                    ));
                }
            }
        }
    }

    // Objects validation
    let mut seen_ids = HashSet::new();
    for (idx, obj) in scene.objects.iter().enumerate() {
        let p = format!("objects[{idx}]");
        if obj.id.trim().is_empty() {
            diags.push(Diagnostic::new(
                format!("{p}.id"),
                "EMPTY_ID",
                "object id cannot be empty",
            ));
        } else if !seen_ids.insert(obj.id.clone()) {
            diags.push(Diagnostic::new(
                format!("{p}.id"),
                "DUPLICATE_OBJECT_ID",
                format!("duplicate object id '{}'", obj.id),
            ));
        }

        if let Some(mat_id) = &obj.material {
            if !scene.materials.contains_key(mat_id) {
                diags.push(Diagnostic::new(
                    format!("{p}.material"),
                    "UNKNOWN_MATERIAL",
                    format!("material '{mat_id}' is not defined in scene.materials"),
                ));
            }
        }

        check_vec3_finite(&format!("{p}.transform.position"), obj.transform.position, &mut diags);
        check_vec3_finite(
            &format!("{p}.transform.rotation_deg"),
            obj.transform.rotation_deg,
            &mut diags,
        );
        check_vec3_finite(&format!("{p}.transform.scale"), obj.transform.scale, &mut diags);
        if obj.transform.scale.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
            diags.push(Diagnostic::new(
                format!("{p}.transform.scale"),
                "INVALID_SCALE",
                "all scale components must be finite and > 0",
            ));
        }

        match &obj.geometry {
            GeometrySpec::Box { size } => {
                if size.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry.size"),
                        "INVALID_GEOMETRY",
                        "box size dimensions must be > 0",
                    ));
                }
            }
            GeometrySpec::Sphere {
                radius,
                segments,
                rings,
            } => {
                if !radius.is_finite() || *radius <= 0.0 || *segments < 4 || *rings < 3 {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry"),
                        "INVALID_GEOMETRY",
                        "sphere requires radius > 0, segments >= 4, rings >= 3",
                    ));
                }
            }
            GeometrySpec::Cylinder {
                radius_top,
                radius_bottom,
                height,
                segments,
            } => {
                if *radius_top < 0.0
                    || *radius_bottom < 0.0
                    || (*radius_top <= 0.0 && *radius_bottom <= 0.0)
                    || *height <= 0.0
                    || *segments < 4
                {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry"),
                        "INVALID_GEOMETRY",
                        "cylinder requires non-negative radii (at least one > 0), height > 0, segments >= 4",
                    ));
                }
            }
            GeometrySpec::Plane { width, depth } => {
                if !width.is_finite() || !depth.is_finite() || *width <= 0.0 || *depth <= 0.0 {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry"),
                        "INVALID_GEOMETRY",
                        "plane requires width > 0 and depth > 0",
                    ));
                }
            }
            GeometrySpec::Cone {
                radius,
                height,
                segments,
            } => {
                if *radius <= 0.0 || *height <= 0.0 || *segments < 4 {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry"),
                        "INVALID_GEOMETRY",
                        "cone requires radius > 0, height > 0, segments >= 4",
                    ));
                }
            }
            GeometrySpec::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => {
                if *major_radius <= 0.0
                    || *minor_radius <= 0.0
                    || *major_segments < 6
                    || *minor_segments < 4
                {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry"),
                        "INVALID_GEOMETRY",
                        "torus requires positive radii and segments >= 6/4",
                    ));
                }
            }
            GeometrySpec::Gltf { path, .. } | GeometrySpec::Obj { path, .. } => {
                if path.trim().is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry.path"),
                        "EMPTY_PATH",
                        "asset path cannot be empty",
                    ));
                } else if check_files && !Path::new(path).is_file() {
                    diags.push(Diagnostic::new(
                        format!("{p}.geometry.path"),
                        "FILE_NOT_FOUND",
                        format!("asset file not found: {path}"),
                    ));
                }
            }
        }
    }

    // Constraint validation
    for (idx, c) in scene.constraints.iter().enumerate() {
        let p = format!("constraints[{idx}]");
        match c {
            SpatialConstraintSpec::PlaceOn {
                object_id,
                target_id,
                ..
            }
            | SpatialConstraintSpec::AlignTo {
                object_id,
                target_id,
                ..
            } => {
                if object_id == target_id {
                    diags.push(Diagnostic::new(
                        p.clone(),
                        "SELF_CONSTRAINT",
                        format!("object '{object_id}' cannot reference itself"),
                    ));
                }
                if !seen_ids.contains(object_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.object_id"),
                        "UNKNOWN_OBJECT",
                        format!("unknown object '{object_id}'"),
                    ));
                }
                if !seen_ids.contains(target_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.target_id"),
                        "UNKNOWN_OBJECT",
                        format!("unknown target '{target_id}'"),
                    ));
                }
            }
            SpatialConstraintSpec::FaceToward {
                object_id,
                target_id,
                point,
            } => {
                if !seen_ids.contains(object_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.object_id"),
                        "UNKNOWN_OBJECT",
                        format!("unknown object '{object_id}'"),
                    ));
                }
                match (target_id, point) {
                    (Some(t), _) => {
                        if t == object_id {
                            diags.push(Diagnostic::new(
                                p,
                                "SELF_CONSTRAINT",
                                format!("object '{object_id}' cannot face itself"),
                            ));
                        } else if !seen_ids.contains(t) {
                            diags.push(Diagnostic::new(
                                format!("{p}.target_id"),
                                "UNKNOWN_OBJECT",
                                format!("unknown target '{t}'"),
                            ));
                        }
                    }
                    (None, Some(pt)) => check_vec3_finite(&format!("{p}.point"), *pt, &mut diags),
                    (None, None) => diags.push(Diagnostic::new(
                        p,
                        "MISSING_TARGET",
                        "face_toward requires either target_id or point",
                    )),
                }
            }
        }
    }

    diags
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::SceneObject;

    #[test]
    fn catches_duplicate_ids_and_unknown_material() {
        let mut s = SceneDocument::default();
        s.objects.push(SceneObject {
            id: "a".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            material: Some("missing".into()),
            transform: Default::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        s.objects.push(s.objects[0].clone());
        let d = validate_scene(&s, false);
        assert!(d.iter().any(|x| x.code == "DUPLICATE_OBJECT_ID"));
        assert!(d.iter().any(|x| x.code == "UNKNOWN_MATERIAL"));
    }
}
