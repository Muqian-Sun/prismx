use crate::protocol::Diagnostic;
use crate::scene::{
    AnimationTrackSpec, ArrayPatternSpec, EnvironmentSpec, GeometrySpec, LightSpec,
    ProceduralTextureSpec, RenderVideoOptions, SceneDocument, SpatialConstraintSpec,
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

fn validate_geometry_spec(
    geom: &GeometrySpec,
    p: &str,
    check_files: bool,
    diags: &mut Vec<Diagnostic>,
) {
    match geom {
        GeometrySpec::Box { size } => {
            if size.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                diags.push(Diagnostic::new(
                    format!("{p}.size"),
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
                    p.to_string(),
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
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "cylinder requires non-negative radii (at least one > 0), height > 0, segments >= 4",
                ));
            }
        }
        GeometrySpec::Plane { width, depth } => {
            if !width.is_finite() || !depth.is_finite() || *width <= 0.0 || *depth <= 0.0 {
                diags.push(Diagnostic::new(
                    p.to_string(),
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
                    p.to_string(),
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
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "torus requires positive radii and segments >= 6/4",
                ));
            }
        }
        GeometrySpec::Gltf { path, .. } | GeometrySpec::Obj { path, .. } => {
            if path.trim().is_empty() {
                diags.push(Diagnostic::new(
                    format!("{p}.path"),
                    "EMPTY_PATH",
                    "asset path cannot be empty",
                ));
            } else if check_files && !Path::new(path).is_file() {
                diags.push(Diagnostic::new(
                    format!("{p}.path"),
                    "FILE_NOT_FOUND",
                    format!("asset file not found: {path}"),
                ));
            }
        }
        GeometrySpec::Extrude {
            profile,
            holes,
            depth,
            bevel_size,
            ..
        } => {
            if profile.len() < 3 || profile.iter().any(|xy| !xy[0].is_finite() || !xy[1].is_finite()) {
                diags.push(Diagnostic::new(
                    format!("{p}.profile"),
                    "INVALID_GEOMETRY",
                    "extrude profile requires >= 3 finite 2D points",
                ));
            }
            for (hi, hole) in holes.iter().enumerate() {
                if hole.len() < 3 || hole.iter().any(|xy| !xy[0].is_finite() || !xy[1].is_finite()) {
                    diags.push(Diagnostic::new(
                        format!("{p}.holes[{hi}]"),
                        "INVALID_GEOMETRY",
                        "extrude hole requires >= 3 finite 2D points",
                    ));
                }
            }
            if !depth.is_finite() || *depth <= 0.0 || !bevel_size.is_finite() || *bevel_size < 0.0 {
                diags.push(Diagnostic::new(
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "extrude requires depth > 0 and bevel_size >= 0",
                ));
            }
        }
        GeometrySpec::Lathe {
            profile,
            segments,
            phi_length_deg,
            ..
        } => {
            if profile.len() < 2 || profile.iter().any(|xy| !xy[0].is_finite() || !xy[1].is_finite() || xy[0] < 0.0) {
                diags.push(Diagnostic::new(
                    format!("{p}.profile"),
                    "INVALID_GEOMETRY",
                    "lathe profile requires >= 2 finite points with radius x >= 0",
                ));
            }
            if *segments < 3 || !phi_length_deg.is_finite() || *phi_length_deg <= 0.0 || *phi_length_deg > 360.0 {
                diags.push(Diagnostic::new(
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "lathe requires segments >= 3 and 0 < phi_length_deg <= 360",
                ));
            }
        }
        GeometrySpec::Sweep {
            profile,
            path,
            scale_end,
            ..
        } => {
            if profile.len() < 3 || profile.iter().any(|xy| !xy[0].is_finite() || !xy[1].is_finite()) {
                diags.push(Diagnostic::new(
                    format!("{p}.profile"),
                    "INVALID_GEOMETRY",
                    "sweep profile requires >= 3 finite 2D points",
                ));
            }
            if path.len() < 2 || path.iter().any(|pt| !pt.iter().all(|v| v.is_finite())) {
                diags.push(Diagnostic::new(
                    format!("{p}.path"),
                    "INVALID_GEOMETRY",
                    "sweep path requires >= 2 finite 3D points",
                ));
            }
            if !scale_end.is_finite() || *scale_end <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{p}.scale_end"),
                    "INVALID_GEOMETRY",
                    "sweep scale_end must be > 0",
                ));
            }
        }
        GeometrySpec::BevelBox {
            size,
            bevel_radius,
            ..
        } => {
            let min_dim = size.iter().copied().fold(f32::INFINITY, f32::min);
            if size.iter().any(|&s| !s.is_finite() || s <= 0.0)
                || !bevel_radius.is_finite()
                || *bevel_radius < 0.0
                || *bevel_radius >= 0.5 * min_dim
            {
                diags.push(Diagnostic::new(
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "bevel_box requires positive size and 0 <= bevel_radius < 0.5 * min(size)",
                ));
            }
        }
        GeometrySpec::Text3D {
            text,
            font_path,
            size_m,
            depth,
            bevel_size,
            ..
        } => {
            if text.is_empty() {
                diags.push(Diagnostic::new(
                    format!("{p}.text"),
                    "INVALID_GEOMETRY",
                    "text_3d text cannot be empty",
                ));
            }
            if !size_m.is_finite() || *size_m <= 0.0 || !depth.is_finite() || *depth <= 0.0 || *bevel_size < 0.0 {
                diags.push(Diagnostic::new(
                    p.to_string(),
                    "INVALID_GEOMETRY",
                    "text_3d requires size_m > 0, depth > 0, bevel_size >= 0",
                ));
            }
            if check_files {
                if let Some(fp) = font_path {
                    if !Path::new(fp).is_file() {
                        diags.push(Diagnostic::new(
                            format!("{p}.font_path"),
                            "FILE_NOT_FOUND",
                            format!("font file not found: {fp}"),
                        ));
                    }
                }
            }
        }
        GeometrySpec::Csg { left, right, .. } => {
            validate_geometry_spec(&left.geometry, &format!("{p}.left.geometry"), check_files, diags);
            validate_geometry_spec(&right.geometry, &format!("{p}.right.geometry"), check_files, diags);
            check_vec3_finite(&format!("{p}.left.transform.position"), left.transform.position, diags);
            check_vec3_finite(&format!("{p}.right.transform.position"), right.transform.position, diags);
        }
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
    if let Some(fl) = scene.camera.focal_length_mm {
        if !fl.is_finite() || !(1.0..=2000.0).contains(&fl) {
            diags.push(Diagnostic::new(
                "camera.focal_length_mm",
                "INVALID_CAMERA",
                "focal_length_mm must be in [1, 2000]",
            ));
        }
    }
    if !scene.camera.sensor_height_mm.is_finite() || scene.camera.sensor_height_mm <= 0.0 {
        diags.push(Diagnostic::new(
            "camera.sensor_height_mm",
            "INVALID_CAMERA",
            "sensor_height_mm must be > 0",
        ));
    }
    if let Some(fstop) = scene.camera.f_stop {
        if !fstop.is_finite() || fstop < 0.5 {
            diags.push(Diagnostic::new(
                "camera.f_stop",
                "INVALID_CAMERA",
                "f_stop must be >= 0.5",
            ));
        }
    }
    if let Some(fd) = scene.camera.focus_distance_m {
        if !fd.is_finite() || fd <= 0.0 {
            diags.push(Diagnostic::new(
                "camera.focus_distance_m",
                "INVALID_CAMERA",
                "focus_distance_m must be > 0",
            ));
        }
    }
    if !scene.camera.shutter_angle_deg.is_finite()
        || !(0.0..=360.0).contains(&scene.camera.shutter_angle_deg)
    {
        diags.push(Diagnostic::new(
            "camera.shutter_angle_deg",
            "INVALID_CAMERA",
            "shutter_angle_deg must be in [0, 360]",
        ));
    }

    if !scene.timeline.fps.is_finite() || scene.timeline.fps <= 0.0 || scene.timeline.fps > 240.0 {
        diags.push(Diagnostic::new(
            "timeline.fps",
            "INVALID_TIMELINE",
            "timeline.fps must be in (0, 240]",
        ));
    }
    if !scene.timeline.duration_s.is_finite() || scene.timeline.duration_s < 0.0 {
        diags.push(Diagnostic::new(
            "timeline.duration_s",
            "INVALID_TIMELINE",
            "timeline.duration_s must be >= 0",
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

        validate_geometry_spec(&obj.geometry, &format!("{p}.geometry"), check_files, &mut diags);

        if let Some(pat) = &obj.array_pattern {
            match pat {
                ArrayPatternSpec::Linear { count, .. } => {
                    if *count == 0 {
                        diags.push(Diagnostic::new(
                            format!("{p}.array_pattern.count"),
                            "INVALID_ARRAY_PATTERN",
                            "linear array count must be >= 1",
                        ));
                    }
                }
                ArrayPatternSpec::Grid {
                    count_x,
                    count_y,
                    count_z,
                    ..
                } => {
                    if *count_x == 0 || *count_y == 0 || *count_z == 0 {
                        diags.push(Diagnostic::new(
                            format!("{p}.array_pattern"),
                            "INVALID_ARRAY_PATTERN",
                            "grid array counts must all be >= 1",
                        ));
                    }
                }
                ArrayPatternSpec::Radial { count, radius, .. } => {
                    if *count == 0 || !radius.is_finite() || *radius < 0.0 {
                        diags.push(Diagnostic::new(
                            format!("{p}.array_pattern"),
                            "INVALID_ARRAY_PATTERN",
                            "radial array requires count >= 1 and radius >= 0",
                        ));
                    }
                }
            }
        }
        if let Some(rb) = &obj.rigid_body {
            if !rb.mass.is_finite() || rb.mass <= 0.0 {
                diags.push(Diagnostic::new(
                    format!("{p}.rigid_body.mass"),
                    "INVALID_RIGID_BODY",
                    "rigid_body mass must be > 0",
                ));
            }
            if !rb.restitution.is_finite() || !(0.0..=1.0).contains(&rb.restitution) {
                diags.push(Diagnostic::new(
                    format!("{p}.rigid_body.restitution"),
                    "INVALID_RIGID_BODY",
                    "rigid_body restitution must be in [0, 1]",
                ));
            }
            if !rb.friction.is_finite() || rb.friction < 0.0 {
                diags.push(Diagnostic::new(
                    format!("{p}.rigid_body.friction"),
                    "INVALID_RIGID_BODY",
                    "rigid_body friction must be >= 0",
                ));
            }
        }
    }

    if let Some(focus_id) = &scene.camera.focus_target_id {
        if !seen_ids.contains(focus_id) {
            diags.push(Diagnostic::new(
                "camera.focus_target_id",
                "UNKNOWN_OBJECT",
                format!("camera focus_target_id '{focus_id}' does not exist"),
            ));
        }
    }

    // Animation tracks validation
    for (idx, track) in scene.animations.iter().enumerate() {
        let p = format!("animations[{idx}]");
        match track {
            AnimationTrackSpec::ObjectPosition {
                object_id,
                keyframes,
            }
            | AnimationTrackSpec::ObjectRotationDeg {
                object_id,
                keyframes,
            }
            | AnimationTrackSpec::ObjectScale {
                object_id,
                keyframes,
            } => {
                if !seen_ids.contains(object_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.object_id"),
                        "UNKNOWN_OBJECT",
                        format!("unknown object '{object_id}' in animation track"),
                    ));
                }
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "animation track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::ObjectMorphWeight {
                object_id,
                keyframes,
                ..
            } => {
                if !seen_ids.contains(object_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.object_id"),
                        "UNKNOWN_OBJECT",
                        format!("unknown object '{object_id}' in animation track"),
                    ));
                }
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "morph animation track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::MaterialBaseColor {
                material_id,
                keyframes,
            } => {
                if !scene.materials.contains_key(material_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.material_id"),
                        "UNKNOWN_MATERIAL",
                        format!("unknown material '{material_id}' in animation track"),
                    ));
                }
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "material color track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::MaterialRoughness {
                material_id,
                keyframes,
            } => {
                if !scene.materials.contains_key(material_id) {
                    diags.push(Diagnostic::new(
                        format!("{p}.material_id"),
                        "UNKNOWN_MATERIAL",
                        format!("unknown material '{material_id}' in animation track"),
                    ));
                }
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "material roughness track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::LightIntensity {
                light_index,
                keyframes,
            } => {
                if *light_index >= scene.lights.len() {
                    diags.push(Diagnostic::new(
                        format!("{p}.light_index"),
                        "UNKNOWN_LIGHT",
                        format!("light_index {light_index} out of bounds"),
                    ));
                }
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "light intensity track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::CameraPosition { keyframes }
            | AnimationTrackSpec::CameraTarget { keyframes } => {
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "camera track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::CameraFocalLength { keyframes } => {
                if keyframes.is_empty() {
                    diags.push(Diagnostic::new(
                        format!("{p}.keyframes"),
                        "EMPTY_TRACK",
                        "camera focal length track requires >= 1 keyframe",
                    ));
                }
            }
            AnimationTrackSpec::CameraOrbit {
                radius,
                start_time_s,
                end_time_s,
                ..
            } => {
                if !radius.is_finite() || *radius <= 0.0 || end_time_s <= start_time_s {
                    diags.push(Diagnostic::new(
                        p,
                        "INVALID_CAMERA_TRACK",
                        "camera orbit requires radius > 0 and end_time_s > start_time_s",
                    ));
                }
            }
            AnimationTrackSpec::CameraSpline {
                points,
                start_time_s,
                end_time_s,
                ..
            } => {
                if points.len() < 2 || end_time_s <= start_time_s {
                    diags.push(Diagnostic::new(
                        p,
                        "INVALID_CAMERA_TRACK",
                        "camera spline requires >= 2 points and end_time_s > start_time_s",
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

pub fn validate_render_video_options(
    scene: &SceneDocument,
    options: &RenderVideoOptions,
) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    if options.output_path.trim().is_empty() {
        diags.push(Diagnostic::new(
            "options.output_path",
            "EMPTY_OUTPUT_PATH",
            "output_path cannot be empty",
        ));
    }
    if options.format.uses_yuv420() && (scene.width % 2 != 0 || scene.height % 2 != 0) {
        diags.push(Diagnostic::new(
            "scene.dimensions",
            "VIDEO_ODD_DIMENSIONS",
            format!(
                "YUV420 video format {:?} requires even width and height, got {}x{}",
                options.format, scene.width, scene.height
            ),
        ));
    }
    if let Some(end_f) = options.end_frame {
        if end_f < options.start_frame {
            diags.push(Diagnostic::new(
                "options.end_frame",
                "INVALID_FRAME_RANGE",
                format!(
                    "end_frame ({end_f}) must be >= start_frame ({})",
                    options.start_frame
                ),
            ));
        }
    }
    let fps = options.fps.unwrap_or(scene.timeline.fps);
    if !fps.is_finite() || fps <= 0.0 || fps > 240.0 {
        diags.push(Diagnostic::new(
            "options.fps",
            "INVALID_FPS",
            format!("fps ({fps}) must be finite and in (0, 240]"),
        ));
    }
    if options.bitrate_kbps == 0 {
        diags.push(Diagnostic::new(
            "options.bitrate_kbps",
            "INVALID_BITRATE",
            "bitrate_kbps must be > 0",
        ));
    }
    if let Some(dm) = options.depth_max_m {
        if !dm.is_finite() || dm <= scene.camera.near || dm <= 0.0 {
            diags.push(Diagnostic::new(
                "options.depth_max_m",
                "INVALID_DEPTH_RANGE",
                format!(
                    "depth_max_m ({dm}) must be finite and > camera.near ({})",
                    scene.camera.near
                ),
            ));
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
            ..Default::default()
        });
        s.objects.push(s.objects[0].clone());
        let d = validate_scene(&s, false);
        assert!(d.iter().any(|x| x.code == "DUPLICATE_OBJECT_ID"));
        assert!(d.iter().any(|x| x.code == "UNKNOWN_MATERIAL"));
    }

    #[test]
    fn catches_invalid_m2_camera_csg_and_animation_references() {
        use crate::scene::{CameraSpec, CsgOp, CsgOperand};
        let mut s = SceneDocument::default();
        s.camera = CameraSpec {
            focal_length_mm: Some(0.2),
            f_stop: Some(0.1),
            focus_target_id: Some("ghost".into()),
            ..Default::default()
        };
        s.objects.push(SceneObject {
            id: "bad_csg".into(),
            geometry: GeometrySpec::Csg {
                op: CsgOp::Difference,
                left: Box::new(CsgOperand {
                    geometry: GeometrySpec::BevelBox {
                        size: [1.0, 1.0, 1.0],
                        bevel_radius: 0.6,
                        bevel_segments: 2,
                    },
                    transform: Default::default(),
                }),
                right: Box::new(CsgOperand {
                    geometry: GeometrySpec::Box {
                        size: [0.5, 0.5, 0.5],
                    },
                    transform: Default::default(),
                }),
            },
            ..Default::default()
        });
        s.animations.push(AnimationTrackSpec::ObjectPosition {
            object_id: "missing_obj".into(),
            keyframes: vec![],
        });
        let d = validate_scene(&s, false);
        let codes: HashSet<&str> = d.iter().map(|x| x.code.as_str()).collect();
        assert!(codes.contains("INVALID_CAMERA"), "{d:?}");
        assert!(codes.contains("UNKNOWN_OBJECT"), "{d:?}");
        assert!(codes.contains("INVALID_GEOMETRY"), "{d:?}");
        assert!(codes.contains("EMPTY_TRACK"), "{d:?}");
    }

    #[test]
    fn catches_invalid_m3_video_options() {
        let mut s = SceneDocument::default();
        s.width = 321;
        s.height = 180;
        let opts = RenderVideoOptions {
            start_frame: 10,
            end_frame: Some(4),
            output_path: " ".into(),
            bitrate_kbps: 0,
            fps: Some(-5.0),
            depth_max_m: Some(0.01),
            ..Default::default()
        };
        let d = validate_render_video_options(&s, &opts);
        let codes: HashSet<&str> = d.iter().map(|x| x.code.as_str()).collect();
        assert!(codes.contains("VIDEO_ODD_DIMENSIONS"), "{d:?}");
        assert!(codes.contains("INVALID_FRAME_RANGE"), "{d:?}");
        assert!(codes.contains("EMPTY_OUTPUT_PATH"), "{d:?}");
        assert!(codes.contains("INVALID_BITRATE"), "{d:?}");
        assert!(codes.contains("INVALID_FPS"), "{d:?}");
        assert!(codes.contains("INVALID_DEPTH_RANGE"), "{d:?}");
    }
}
