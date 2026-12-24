use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use prismx_encode::{
    write_exr, write_framex_manifest, write_png, write_png16, EncodeError, FramexLayerSuggestion,
    FramexManifest, ManifestAovEntry, ManifestCameraFrame, ManifestObjectIdEntry,
    VideoStreamWriter,
};
use prismx_geom::{
    build_world_bvh, inspect_asset, resolve_scene_objects, GeomError, SessionAssetCache,
};
use prismx_inspect::{analyze_lighting, inspect_framing, inspect_spatial, inspect_timeline};
use prismx_ir::{
    compute_effective_duration_s, decode_request, validate_render_video_options, validate_scene,
    AovPass, Diagnostic, EnvironmentSpec, OutputFormat, ProtocolRequest, RenderStillOptions,
    RuntimeCommand, SceneDocument, ToneMapper, VideoFormat,
};
use prismx_physics::{bake_scene_physics, settle_scene, solve_scene_constraints, PhysicsError};
use prismx_preview::{start_preview_server, PreviewHandle};
use prismx_render::{
    build_object_id_legend, encode_aov_rgba16, encode_aov_rgba8, extract_aov_hdr, hdr_to_rgba16,
    hdr_to_rgba8, probe_host, render_hdr_frame_with_gbuffer, render_scene_frame_with_aovs,
    GpuContext, HostProbeReport, ObjectIdLegendEntry, RenderError,
};
use serde::Serialize;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MAX_SESSION_FRAME_BYTES: usize = 128 * 1024 * 1024;

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum RuntimeEvent<T: Serialize> {
    Result {
        ok: bool,
        data: T,
    },
    Error {
        ok: bool,
        code: String,
        message: String,
        diagnostics: Vec<Diagnostic>,
    },
}

#[derive(Serialize)]
struct RenderStillResult {
    output_path: String,
    width: u32,
    height: u32,
    format: OutputFormat,
    engine_used: prismx_ir::RenderEngine,
    backend_used: String,
    gpu_device: Option<String>,
    tone_mapper: prismx_ir::ToneMapper,
    elapsed_ms: f64,
    aovs: BTreeMap<String, String>,
    manifest_path: Option<String>,
    object_id_legend: Vec<ObjectIdLegendEntry>,
}

#[derive(Serialize)]
struct RenderVideoResult {
    output_path: String,
    format: VideoFormat,
    width: u32,
    height: u32,
    fps: f32,
    start_frame: u32,
    end_frame: u32,
    frame_count: u32,
    duration_s: f32,
    engine_used: prismx_ir::RenderEngine,
    backend_used: String,
    gpu_device: Option<String>,
    aov_dir: Option<String>,
    aovs: BTreeMap<String, String>,
    manifest_path: Option<String>,
    elapsed_ms: f64,
}

#[derive(Default)]
struct SessionState {
    probe_cache: Option<HostProbeReport>,
    asset_cache: SessionAssetCache,
    gpu_ctx: Option<GpuContext>,
    preview: Option<PreviewHandle>,
}

fn error_code_for_encode(err: &EncodeError) -> &'static str {
    match err {
        EncodeError::SidecarUnavailable(_) => "SIDECAR_UNAVAILABLE",
        _ => "ENCODE_FAILED",
    }
}

fn format_ext(fmt: OutputFormat) -> &'static str {
    match fmt {
        OutputFormat::Png | OutputFormat::Png16 => "png",
        OutputFormat::Exr => "exr",
    }
}

fn format_name(fmt: OutputFormat) -> &'static str {
    match fmt {
        OutputFormat::Png => "png",
        OutputFormat::Png16 => "png16",
        OutputFormat::Exr => "exr",
    }
}

fn aov_color_encoding(pass: AovPass, fmt: OutputFormat, tone_mapper: ToneMapper) -> String {
    match (pass, fmt) {
        (AovPass::Beauty, OutputFormat::Exr) => "linear_rec709_hdr".into(),
        (AovPass::Beauty, _) => match tone_mapper {
            ToneMapper::AgX => "srgb_agx".into(),
            ToneMapper::Aces => "srgb_aces".into(),
            ToneMapper::Linear => "srgb_linear".into(),
        },
        (AovPass::Depth, OutputFormat::Exr) => "linear_meters".into(),
        (AovPass::Depth, _) => "linear_normalized_near_white".into(),
        (AovPass::Normal, OutputFormat::Exr) => "signed_world_normal".into(),
        (AovPass::Normal, _) => "unit_encoded_01_world_normal".into(),
        (AovPass::ObjectId, OutputFormat::Exr) => "r_index_1based_gb_palette".into(),
        (AovPass::ObjectId, _) => "deterministic_palette_rgb".into(),
        (AovPass::ShadowCatcher, _) => "straight_alpha_shadow_matte".into(),
        (AovPass::Alpha, _) => "linear_coverage_matte".into(),
    }
}

fn write_image_output(
    path: &Path,
    format: OutputFormat,
    width: u32,
    height: u32,
    pass: AovPass,
    hdr_data: &[[f32; 4]],
    tone_mapper: ToneMapper,
) -> Result<(), EncodeError> {
    match format {
        OutputFormat::Png => {
            let rgba8 = encode_aov_rgba8(pass, hdr_data, tone_mapper);
            write_png(path, width, height, rgba8)
        }
        OutputFormat::Png16 => {
            let rgba16 = encode_aov_rgba16(pass, hdr_data, tone_mapper);
            write_png16(path, width, height, rgba16)
        }
        OutputFormat::Exr => write_exr(path, width, height, hdr_data),
    }
}

fn compute_depth_range(scene: &SceneDocument, depth_max_override: Option<f32>) -> [f32; 2] {
    let near = scene.camera.near.max(1e-4);
    let max_d = depth_max_override
        .unwrap_or_else(|| scene.camera.far.min(100.0).max(near + 1.0))
        .max(near + 1e-3);
    [near, max_d]
}

fn build_camera_frame(frame: u32, time_s: f32, eval_scene: &SceneDocument) -> ManifestCameraFrame {
    let aspect = eval_scene.width as f32 / eval_scene.height.max(1) as f32;
    let vp = (eval_scene.camera.projection_matrix(aspect) * eval_scene.camera.view_matrix())
        .to_cols_array_2d();
    ManifestCameraFrame {
        frame,
        time_s,
        position: eval_scene.camera.position,
        target: eval_scene.camera.target,
        up: eval_scene.camera.up,
        fov_y_deg: eval_scene.camera.effective_fov_y_deg(),
        focal_length_mm: eval_scene.camera.focal_length_mm,
        f_stop: eval_scene.camera.f_stop,
        focus_distance_m: eval_scene.camera.focus_distance_m,
        near: eval_scene.camera.near,
        far: eval_scene.camera.far,
        view_proj_col_major: vp,
    }
}

fn build_framex_layers(
    primary_path: &str,
    is_video: bool,
    is_sequence: bool,
    has_alpha: bool,
    aovs: &BTreeMap<String, ManifestAovEntry>,
) -> Vec<FramexLayerSuggestion> {
    let primary_kind = if is_sequence {
        "image_sequence"
    } else if is_video {
        "video"
    } else {
        "image"
    };
    let alpha_mode = if has_alpha { "straight" } else { "opaque" };
    let mut layers = vec![FramexLayerSuggestion {
        role: "beauty_foreground".into(),
        kind: primary_kind.into(),
        path: primary_path.to_string(),
        blend_mode: "normal".into(),
        alpha_mode: alpha_mode.into(),
    }];
    if let Some(sc) = aovs.get("shadow_catcher") {
        layers.push(FramexLayerSuggestion {
            role: "shadow_catcher".into(),
            kind: if is_video || is_sequence {
                "image_sequence".into()
            } else {
                "image".into()
            },
            path: sc.path.clone(),
            blend_mode: "normal".into(),
            alpha_mode: "straight".into(),
        });
    }
    if let Some(dep) = aovs.get("depth") {
        layers.push(FramexLayerSuggestion {
            role: "depth_map".into(),
            kind: if is_video || is_sequence {
                "image_sequence".into()
            } else {
                "image".into()
            },
            path: dep.path.clone(),
            blend_mode: "data".into(),
            alpha_mode: "opaque".into(),
        });
    }
    layers
}

fn emit_json_line<T: Serialize>(val: &T) {
    let mut out = io::stdout().lock();
    if let Ok(line) = serde_json::to_string(val) {
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn emit_error(code: &str, message: impl Into<String>, diagnostics: Vec<Diagnostic>) {
    emit_json_line(&RuntimeEvent::<()>::Error {
        ok: false,
        code: code.to_string(),
        message: message.into(),
        diagnostics,
    });
}

fn error_code_for_render(err: &RenderError) -> &'static str {
    match err {
        RenderError::GpuUnavailable(_) => "GPU_UNAVAILABLE",
        RenderError::GpuError(_) => "GPU_ERROR",
        RenderError::Geom(_) => "ASSET_LOAD_FAILED",
        RenderError::InvalidParam(_) => "INVALID_PARAM",
    }
}

fn resolve_and_solve(
    scene: &SceneDocument,
    cache: Option<&mut SessionAssetCache>,
) -> Result<Vec<prismx_geom::ResolvedObject>, (&'static str, String, Vec<Diagnostic>)> {
    let diags = validate_scene(scene, true);
    if !diags.is_empty() {
        return Err(("VALIDATION_FAILED", "scene validation failed".into(), diags));
    }
    let mut objects = resolve_scene_objects(scene, cache).map_err(|e: GeomError| {
        ("ASSET_LOAD_FAILED", e.to_string(), Vec::new())
    })?;
    solve_scene_constraints(scene, &mut objects).map_err(|e: PhysicsError| {
        ("CONSTRAINT_ERROR", e.to_string(), Vec::new())
    })?;
    Ok(objects)
}

fn build_material_indices(
    scene: &SceneDocument,
    objects: &[prismx_geom::ResolvedObject],
) -> BTreeMap<String, u32> {
    let mut map = BTreeMap::new();
    for (idx, name) in scene.materials.keys().enumerate() {
        map.insert(name.clone(), (idx + 1) as u32);
    }
    let _ = objects;
    map
}

fn dispatch_request(req: ProtocolRequest, state: &mut SessionState) -> ExitCode {
    match req.command {
        RuntimeCommand::Probe => {
            if state.probe_cache.is_none() {
                state.probe_cache = Some(probe_host());
            }
            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: state.probe_cache.as_ref().unwrap(),
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::Validate { scene } => {
            let diags = validate_scene(&scene, true);
            if diags.is_empty() {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: serde_json::json!({ "valid": true, "diagnostics": [] }),
                });
                ExitCode::SUCCESS
            } else {
                emit_error("VALIDATION_FAILED", "scene validation failed", diags);
                ExitCode::from(1)
            }
        }
        RuntimeCommand::InspectAsset { path, up_axis } => match inspect_asset(&path, up_axis) {
            Ok(report) => {
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: report,
                });
                ExitCode::SUCCESS
            }
            Err(err) => {
                emit_error("ASSET_LOAD_FAILED", err.to_string(), Vec::new());
                ExitCode::from(1)
            }
        },
        RuntimeCommand::InspectSpatial { scene } => {
            match resolve_and_solve(&scene, Some(&mut state.asset_cache)) {
                Ok(objects) => {
                    let report = inspect_spatial(&scene, &objects);
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: report,
                    });
                    ExitCode::SUCCESS
                }
                Err((code, msg, diags)) => {
                    emit_error(code, msg, diags);
                    ExitCode::from(1)
                }
            }
        }
        RuntimeCommand::InspectFraming {
            scene,
            ray_grid_width,
            ray_grid_height,
        } => match resolve_and_solve(&scene, Some(&mut state.asset_cache)) {
            Ok(objects) => {
                let mat_map = build_material_indices(&scene, &objects);
                let bvh = build_world_bvh(&objects, &mat_map);
                let report =
                    inspect_framing(&scene, &objects, &bvh, ray_grid_width, ray_grid_height);
                emit_json_line(&RuntimeEvent::Result {
                    ok: true,
                    data: report,
                });
                ExitCode::SUCCESS
            }
            Err((code, msg, diags)) => {
                emit_error(code, msg, diags);
                ExitCode::from(1)
            }
        },
        RuntimeCommand::InspectLighting {
            scene,
            samples,
            width,
            height,
            backend,
        } => {
            let mut eval_scene = scene.clone();
            eval_scene.width = width.clamp(16, 1024);
            eval_scene.height = height.clamp(16, 1024);
            let objects = match resolve_and_solve(&eval_scene, Some(&mut state.asset_cache)) {
                Ok(objs) => objs,
                Err((code, msg, diags)) => {
                    emit_error(code, msg, diags);
                    return ExitCode::from(1);
                }
            };
            if state.probe_cache.is_none() {
                state.probe_cache = Some(probe_host());
            }
            let opts = prismx_ir::RenderStillOptions {
                engine: prismx_ir::RenderEngine::PathTrace,
                backend,
                samples: samples.clamp(1, 64),
                max_bounces: 4,
                seed: 42,
                indirect_clamp: 10.0,
                tone_mapper: prismx_ir::ToneMapper::AgX,
                denoise: false,
                denoise_iterations: 0,
                format: OutputFormat::Exr,
                output_path: "inspect_lighting.exr".to_string(),
                ..Default::default()
            };
            let rendered = match render_hdr_frame_with_gbuffer(
                &eval_scene,
                &objects,
                &opts,
                Some(&mut state.asset_cache),
                Some(&mut state.gpu_ctx),
                state.probe_cache.as_ref(),
            ) {
                Ok(r) => r,
                Err(err) => {
                    emit_error(error_code_for_render(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
            };
            let object_ids = rendered.hdr.object_ids.as_deref().unwrap_or(&[]);
            let report = analyze_lighting(
                &eval_scene,
                &objects,
                rendered.hdr.width,
                rendered.hdr.height,
                &rendered.hdr.rgba,
                object_ids,
                &rendered.backend_used,
                opts.samples,
                rendered.elapsed_ms,
            );
            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: report,
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::SettlePhysics {
            scene,
            duration_s,
            substeps_per_sec,
            gravity,
        } => {
            let mut objects = match resolve_and_solve(&scene, Some(&mut state.asset_cache)) {
                Ok(objs) => objs,
                Err((code, msg, diags)) => {
                    emit_error(code, msg, diags);
                    return ExitCode::from(1);
                }
            };
            match settle_scene(&scene, &mut objects, duration_s, substeps_per_sec, gravity) {
                Ok(report) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: report,
                    });
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    emit_error("PHYSICS_SIM_ERROR", err.to_string(), Vec::new());
                    ExitCode::from(1)
                }
            }
        }
        RuntimeCommand::BakePhysics {
            scene,
            duration_s,
            fps,
            substeps_per_sec,
            gravity,
        } => {
            let objects = match resolve_and_solve(&scene, Some(&mut state.asset_cache)) {
                Ok(objs) => objs,
                Err((code, msg, diags)) => {
                    emit_error(code, msg, diags);
                    return ExitCode::from(1);
                }
            };
            match bake_scene_physics(
                &scene,
                &objects,
                duration_s,
                fps,
                substeps_per_sec,
                gravity,
            ) {
                Ok(report) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: report,
                    });
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    emit_error("PHYSICS_SIM_ERROR", err.to_string(), Vec::new());
                    ExitCode::from(1)
                }
            }
        }
        RuntimeCommand::InspectTimeline {
            scene,
            start_frame,
            end_frame,
            fps,
            frame_step,
            ray_grid_width,
            ray_grid_height,
        } => {
            let diags = validate_scene(&scene, true);
            if !diags.is_empty() {
                emit_error("VALIDATION_FAILED", "scene validation failed", diags);
                return ExitCode::from(1);
            }
            match inspect_timeline(
                &scene,
                start_frame,
                end_frame,
                fps,
                frame_step,
                ray_grid_width,
                ray_grid_height,
            ) {
                Ok(report) => {
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: report,
                    });
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    emit_error("TIMELINE_INSPECT_FAILED", err, Vec::new());
                    ExitCode::from(1)
                }
            }
        }
        RuntimeCommand::RenderStill { scene, options } => {
            let mut diags = validate_scene(&scene, true);
            if let Some(dm) = options.depth_max_m {
                if !dm.is_finite() || dm <= scene.camera.near || dm <= 0.0 {
                    diags.push(Diagnostic::new(
                        "options.depth_max_m",
                        "INVALID_DEPTH_RANGE",
                        format!("depth_max_m ({dm}) must be finite and > camera.near"),
                    ));
                }
            }
            if !diags.is_empty() {
                emit_error("VALIDATION_FAILED", "scene validation failed", diags);
                return ExitCode::from(1);
            }
            if state.probe_cache.is_none() {
                state.probe_cache = Some(probe_host());
            }
            let resolved = match render_scene_frame_with_aovs(
                &scene,
                &options,
                Some(&mut state.asset_cache),
                Some(&mut state.gpu_ctx),
                state.probe_cache.as_ref(),
            ) {
                Ok(r) => r,
                Err(err) => {
                    emit_error(error_code_for_render(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
            };

            let out_path = PathBuf::from(&options.output_path);
            let hdr = &resolved.frame.hdr;
            if let Err(err) = write_image_output(
                &out_path,
                options.format,
                hdr.width,
                hdr.height,
                AovPass::Beauty,
                &hdr.rgba,
                options.tone_mapper,
            ) {
                emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                return ExitCode::from(1);
            }

            let depth_range = compute_depth_range(&resolved.evaluated_scene, options.depth_max_m);
            let for_exr = matches!(options.format, OutputFormat::Exr);
            let ext = format_ext(options.format);
            let stem = out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("frame");
            let aov_base_dir = options
                .aov_dir
                .as_ref()
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    out_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from("."))
                });

            let mut aovs_written = BTreeMap::new();
            let mut manifest_aovs = BTreeMap::new();
            for &pass in &options.aovs {
                let aov_file = aov_base_dir.join(format!("{stem}_{}.{ext}", pass.as_str()));
                let pass_hdr = extract_aov_hdr(
                    hdr,
                    pass,
                    &resolved.objects,
                    depth_range[0],
                    depth_range[1],
                    for_exr,
                );
                if let Err(err) = write_image_output(
                    &aov_file,
                    options.format,
                    hdr.width,
                    hdr.height,
                    pass,
                    &pass_hdr,
                    options.tone_mapper,
                ) {
                    emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
                let path_str = aov_file.to_string_lossy().into_owned();
                aovs_written.insert(pass.as_str().to_string(), path_str.clone());
                manifest_aovs.insert(
                    pass.as_str().to_string(),
                    ManifestAovEntry {
                        pass: pass.as_str().to_string(),
                        format: format_name(options.format).to_string(),
                        path: path_str,
                        color_encoding: aov_color_encoding(pass, options.format, options.tone_mapper),
                        depth_range_m: if matches!(pass, AovPass::Depth) {
                            Some(depth_range)
                        } else {
                            None
                        },
                    },
                );
            }

            let legend = if options.write_manifest || !options.aovs.is_empty() {
                build_object_id_legend(&resolved.objects)
            } else {
                Vec::new()
            };

            let manifest_path = if options.write_manifest || !options.aovs.is_empty() {
                let mf_path = aov_base_dir.join("framex_manifest.json");
                let fps = resolved.evaluated_scene.timeline.fps.max(1.0);
                let frame_idx = options.frame.unwrap_or(0);
                let time_s = options.time_s.unwrap_or(frame_idx as f32 / fps);
                let has_alpha = matches!(resolved.evaluated_scene.environment, EnvironmentSpec::Transparent)
                    || resolved.evaluated_scene.objects.iter().any(|o| o.is_shadow_catcher);
                let manifest = FramexManifest {
                    schema_version: "1.0".into(),
                    generator: "prismx 0.1.0".into(),
                    scene_id: resolved.evaluated_scene.id.clone(),
                    width: hdr.width,
                    height: hdr.height,
                    fps,
                    start_frame: frame_idx,
                    end_frame: frame_idx,
                    frame_count: 1,
                    duration_s: 1.0 / fps,
                    tone_mapper: format!("{:?}", options.tone_mapper).to_lowercase(),
                    color_space: if for_exr {
                        "linear_rec709".into()
                    } else {
                        "srgb".into()
                    },
                    alpha_mode: if has_alpha {
                        "straight".into()
                    } else {
                        "opaque".into()
                    },
                    primary_output: options.output_path.clone(),
                    depth_range_m: depth_range,
                    aovs: manifest_aovs.clone(),
                    object_id_legend: legend
                        .iter()
                        .map(|e| ManifestObjectIdEntry {
                            index: e.index,
                            id: e.id.clone(),
                            color_rgb8: e.color_rgb8,
                            color_hex: e.color_hex.clone(),
                        })
                        .collect(),
                    camera_frames: vec![build_camera_frame(frame_idx, time_s, &resolved.evaluated_scene)],
                    framex_layers: build_framex_layers(
                        &options.output_path,
                        false,
                        false,
                        has_alpha,
                        &manifest_aovs,
                    ),
                };
                if let Err(err) = write_framex_manifest(&mf_path, &manifest) {
                    emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
                Some(mf_path.to_string_lossy().into_owned())
            } else {
                None
            };

            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: RenderStillResult {
                    output_path: options.output_path,
                    width: hdr.width,
                    height: hdr.height,
                    format: options.format,
                    engine_used: resolved.frame.engine_used,
                    backend_used: resolved.frame.backend_used,
                    gpu_device: resolved.frame.gpu_device,
                    tone_mapper: options.tone_mapper,
                    elapsed_ms: resolved.frame.elapsed_ms,
                    aovs: aovs_written,
                    manifest_path,
                    object_id_legend: legend,
                },
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::RenderVideo { scene, options } => {
            let t0 = Instant::now();
            let mut diags = validate_scene(&scene, true);
            diags.extend(validate_render_video_options(&scene, &options));
            if !diags.is_empty() {
                emit_error("VALIDATION_FAILED", "video render validation failed", diags);
                return ExitCode::from(1);
            }
            if state.probe_cache.is_none() {
                state.probe_cache = Some(probe_host());
            }

            let fps = options.fps.unwrap_or(scene.timeline.fps).clamp(1.0, 240.0);
            let default_end = (compute_effective_duration_s(&scene) * fps)
                .round()
                .max(options.start_frame as f32) as u32;
            let end_frame = options.end_frame.unwrap_or(default_end).max(options.start_frame);
            let frame_count = end_frame - options.start_frame + 1;

            let mut writer = match VideoStreamWriter::new(
                options.format,
                &options.output_path,
                scene.width,
                scene.height,
                fps,
                options.bitrate_kbps,
                options.ffmpeg_path.as_deref(),
            ) {
                Ok(w) => w,
                Err(err) => {
                    emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
            };

            let out_path = PathBuf::from(&options.output_path);
            let aov_dir_path = if !options.aovs.is_empty() {
                Some(
                    options
                        .aov_dir
                        .as_ref()
                        .map(PathBuf::from)
                        .unwrap_or_else(|| {
                            if options.format.is_sequence() {
                                out_path.join("aovs")
                            } else {
                                let parent = out_path
                                    .parent()
                                    .filter(|p| !p.as_os_str().is_empty())
                                    .map(Path::to_path_buf)
                                    .unwrap_or_else(|| PathBuf::from("."));
                                let stem = out_path
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or("video");
                                parent.join(format!("{stem}_aovs"))
                            }
                        }),
                )
            } else {
                options.aov_dir.as_ref().map(PathBuf::from)
            };

            let depth_range = compute_depth_range(&scene, options.depth_max_m);
            let aov_for_exr = matches!(options.aov_format, OutputFormat::Exr);
            let aov_ext = format_ext(options.aov_format);

            let mut engine_used = options.engine;
            let mut backend_used = String::new();
            let mut gpu_device = None;
            let mut camera_frames = Vec::with_capacity(frame_count as usize);
            let mut legend: Vec<ObjectIdLegendEntry> = Vec::new();

            for f in options.start_frame..=end_frame {
                let frame_opts = RenderStillOptions {
                    engine: options.engine,
                    backend: options.backend,
                    samples: options.samples,
                    max_bounces: options.max_bounces,
                    seed: options.seed.wrapping_add(f as u64 * 1009),
                    indirect_clamp: options.indirect_clamp,
                    denoise: options.denoise,
                    denoise_iterations: options.denoise_iterations,
                    tone_mapper: options.tone_mapper,
                    format: OutputFormat::Png,
                    time_s: Some(f as f32 / fps),
                    frame: Some(f),
                    motion_blur_subframes: options.motion_blur_subframes,
                    aovs: options.aovs.clone(),
                    aov_dir: None,
                    write_manifest: options.write_manifest,
                    depth_max_m: options.depth_max_m,
                    output_path: options.output_path.clone(),
                };
                let resolved = match render_scene_frame_with_aovs(
                    &scene,
                    &frame_opts,
                    Some(&mut state.asset_cache),
                    Some(&mut state.gpu_ctx),
                    state.probe_cache.as_ref(),
                ) {
                    Ok(r) => r,
                    Err(err) => {
                        emit_error(error_code_for_render(&err), err.to_string(), Vec::new());
                        return ExitCode::from(1);
                    }
                };

                engine_used = resolved.frame.engine_used;
                backend_used = resolved.frame.backend_used;
                gpu_device = resolved.frame.gpu_device;

                let hdr = &resolved.frame.hdr;
                let rgba8 = hdr_to_rgba8(&hdr.rgba, options.tone_mapper);
                let rgba16 = if matches!(options.format, VideoFormat::Png16Sequence) {
                    Some(hdr_to_rgba16(&hdr.rgba, options.tone_mapper))
                } else {
                    None
                };

                if let Err(err) = writer.write_frame(
                    f,
                    &rgba8,
                    rgba16.as_deref(),
                    Some(&hdr.rgba),
                ) {
                    emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }

                if let Some(base_aov) = &aov_dir_path {
                    for &pass in &options.aovs {
                        let pass_file = base_aov
                            .join(pass.as_str())
                            .join(format!("frame_{f:04}.{aov_ext}"));
                        let pass_hdr = extract_aov_hdr(
                            hdr,
                            pass,
                            &resolved.objects,
                            depth_range[0],
                            depth_range[1],
                            aov_for_exr,
                        );
                        if let Err(err) = write_image_output(
                            &pass_file,
                            options.aov_format,
                            hdr.width,
                            hdr.height,
                            pass,
                            &pass_hdr,
                            options.tone_mapper,
                        ) {
                            emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                            return ExitCode::from(1);
                        }
                    }
                }

                if legend.is_empty() && (options.write_manifest || !options.aovs.is_empty()) {
                    legend = build_object_id_legend(&resolved.objects);
                }
                if options.write_manifest || !options.aovs.is_empty() {
                    camera_frames.push(build_camera_frame(f, f as f32 / fps, &resolved.evaluated_scene));
                }
            }

            if let Err(err) = writer.finish() {
                emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                return ExitCode::from(1);
            }

            let mut aovs_map = BTreeMap::new();
            let mut manifest_aovs = BTreeMap::new();
            if let Some(base_aov) = &aov_dir_path {
                for &pass in &options.aovs {
                    let pattern = base_aov
                        .join(pass.as_str())
                        .join(format!("frame_%04d.{aov_ext}"))
                        .to_string_lossy()
                        .into_owned();
                    aovs_map.insert(pass.as_str().to_string(), pattern.clone());
                    manifest_aovs.insert(
                        pass.as_str().to_string(),
                        ManifestAovEntry {
                            pass: pass.as_str().to_string(),
                            format: format_name(options.aov_format).to_string(),
                            path: pattern,
                            color_encoding: aov_color_encoding(
                                pass,
                                options.aov_format,
                                options.tone_mapper,
                            ),
                            depth_range_m: if matches!(pass, AovPass::Depth) {
                                Some(depth_range)
                            } else {
                                None
                            },
                        },
                    );
                }
            }

            let manifest_path = if options.write_manifest || !options.aovs.is_empty() {
                let mf_dir = aov_dir_path.clone().unwrap_or_else(|| {
                    if options.format.is_sequence() {
                        out_path.clone()
                    } else {
                        out_path
                            .parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .map(Path::to_path_buf)
                            .unwrap_or_else(|| PathBuf::from("."))
                    }
                });
                let mf_path = mf_dir.join("framex_manifest.json");
                let has_alpha = options.format.has_alpha()
                    && (matches!(scene.environment, EnvironmentSpec::Transparent)
                        || scene.objects.iter().any(|o| o.is_shadow_catcher));
                let manifest = FramexManifest {
                    schema_version: "1.0".into(),
                    generator: "prismx 0.1.0".into(),
                    scene_id: scene.id.clone(),
                    width: scene.width,
                    height: scene.height,
                    fps,
                    start_frame: options.start_frame,
                    end_frame,
                    frame_count,
                    duration_s: frame_count as f32 / fps,
                    tone_mapper: format!("{:?}", options.tone_mapper).to_lowercase(),
                    color_space: if matches!(options.format, VideoFormat::ExrSequence) {
                        "linear_rec709".into()
                    } else {
                        "srgb".into()
                    },
                    alpha_mode: if has_alpha {
                        "straight".into()
                    } else {
                        "opaque".into()
                    },
                    primary_output: options.output_path.clone(),
                    depth_range_m: depth_range,
                    aovs: manifest_aovs.clone(),
                    object_id_legend: legend
                        .iter()
                        .map(|e| ManifestObjectIdEntry {
                            index: e.index,
                            id: e.id.clone(),
                            color_rgb8: e.color_rgb8,
                            color_hex: e.color_hex.clone(),
                        })
                        .collect(),
                    camera_frames,
                    framex_layers: build_framex_layers(
                        &options.output_path,
                        !options.format.is_sequence(),
                        options.format.is_sequence(),
                        has_alpha,
                        &manifest_aovs,
                    ),
                };
                if let Err(err) = write_framex_manifest(&mf_path, &manifest) {
                    emit_error(error_code_for_encode(&err), err.to_string(), Vec::new());
                    return ExitCode::from(1);
                }
                Some(mf_path.to_string_lossy().into_owned())
            } else {
                None
            };

            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: RenderVideoResult {
                    output_path: options.output_path,
                    format: options.format,
                    width: scene.width,
                    height: scene.height,
                    fps,
                    start_frame: options.start_frame,
                    end_frame,
                    frame_count,
                    duration_s: frame_count as f32 / fps,
                    engine_used,
                    backend_used,
                    gpu_device,
                    aov_dir: aov_dir_path.map(|p| p.to_string_lossy().into_owned()),
                    aovs: aovs_map,
                    manifest_path,
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                },
            });
            ExitCode::SUCCESS
        }
        RuntimeCommand::StartPreview {
            scene,
            host,
            port,
            engine,
            backend,
        } => {
            let diags = validate_scene(&scene, true);
            if !diags.is_empty() {
                emit_error("VALIDATION_FAILED", "scene validation failed", diags);
                return ExitCode::from(1);
            }
            if let Some(mut old) = state.preview.take() {
                old.stop();
            }
            match start_preview_server(scene, &host, port, engine, backend) {
                Ok(handle) => {
                    let info = serde_json::json!({
                        "url": handle.url,
                        "host": handle.host,
                        "port": handle.port,
                    });
                    state.preview = Some(handle);
                    emit_json_line(&RuntimeEvent::Result {
                        ok: true,
                        data: info,
                    });
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    emit_error("PREVIEW_START_FAILED", err.to_string(), Vec::new());
                    ExitCode::from(1)
                }
            }
        }
        RuntimeCommand::StopPreview => {
            let stopped = if let Some(mut old) = state.preview.take() {
                old.stop();
                true
            } else {
                false
            };
            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: serde_json::json!({ "stopped": stopped }),
            });
            ExitCode::SUCCESS
        }
    }
}

fn run_single_ipc() -> ExitCode {
    let mut bytes = Vec::new();
    if let Err(err) = io::stdin().lock().read_to_end(&mut bytes) {
        emit_error("IPC_IO_ERROR", err.to_string(), Vec::new());
        return ExitCode::from(1);
    }
    let req = match decode_request(&bytes) {
        Ok(r) => r,
        Err(err) => {
            emit_error("IPC_PROTOCOL_ERROR", err.to_string(), Vec::new());
            return ExitCode::from(1);
        }
    };
    let mut state = SessionState::default();
    dispatch_request(req, &mut state)
}

fn run_persistent_session() -> ExitCode {
    let mut reader = BufReader::new(io::stdin().lock());
    let mut state = SessionState::default();
    let mut len_buf = [0u8; 4];

    loop {
        match reader.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return ExitCode::SUCCESS,
            Err(err) => {
                emit_error("SESSION_IO_ERROR", err.to_string(), Vec::new());
                return ExitCode::from(1);
            }
        }
        let frame_len = u32::from_be_bytes(len_buf) as usize;
        if frame_len == 0 || frame_len > MAX_SESSION_FRAME_BYTES {
            emit_error(
                "SESSION_FRAME_TOO_LARGE",
                format!("invalid session frame length {frame_len}"),
                Vec::new(),
            );
            return ExitCode::from(1);
        }
        let mut payload = vec![0u8; frame_len];
        if let Err(err) = reader.read_exact(&mut payload) {
            emit_error("SESSION_IO_ERROR", err.to_string(), Vec::new());
            return ExitCode::from(1);
        }
        match decode_request(&payload) {
            Ok(req) => {
                let _ = dispatch_request(req, &mut state);
            }
            Err(err) => {
                emit_error("IPC_PROTOCOL_ERROR", err.to_string(), Vec::new());
            }
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!(
            "prismx-runtime is an internal SDK runtime binary. Please use the Python (`prismx`) or TypeScript (`@prismx/sdk`) SDK."
        );
        return ExitCode::from(2);
    }
    match args[1].as_str() {
        "--sdk-ipc" => run_single_ipc(),
        "--sdk-session" => run_persistent_session(),
        _ => {
            eprintln!(
                "prismx-runtime does not accept raw CLI commands. Use the Python or TypeScript SDK."
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_ir::{GeometrySpec, MaterialSpec, RenderBackend, RenderEngine, RenderStillOptions, SceneObject, ToneMapper, TransformSpec};

    #[test]
    fn runtime_dispatch_end_to_end_spatial_framing_and_render() {
        let dir = tempfile::tempdir().unwrap();
        let mut scene = SceneDocument {
            width: 160,
            height: 90,
            ..Default::default()
        };
        scene.materials.insert(
            "red".into(),
            MaterialSpec {
                base_color: [0.9, 0.2, 0.15, 1.0],
                roughness: 0.4,
                ..Default::default()
            },
        );
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane { width: 10.0, depth: 10.0 },
            is_static_support: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "hero".into(),
            geometry: GeometrySpec::Sphere { radius: 0.5, segments: 16, rings: 8 },
            material: Some("red".into()),
            transform: TransformSpec {
                position: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let mut state = SessionState::default();
        let out_png = dir.path().join("frame.png");
        let code = dispatch_request(
            ProtocolRequest {
                magic: "PRMX".into(),
                version: 1,
                sdk_name: "test".into(),
                sdk_version: "0.1.0".into(),
                command: RuntimeCommand::RenderStill {
                    scene,
                    options: RenderStillOptions {
                        engine: RenderEngine::PathTrace,
                        backend: RenderBackend::Cpu,
                        samples: 2,
                        max_bounces: 3,
                        seed: 1,
                        indirect_clamp: 10.0,
                        tone_mapper: ToneMapper::AgX,
                        denoise: false,
                        denoise_iterations: 3,
                        format: OutputFormat::Png,
                        output_path: out_png.to_string_lossy().into_owned(),
                        ..Default::default()
                    },
                },
            },
            &mut state,
        );
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(out_png.is_file());
    }

    #[test]
    fn runtime_inspect_lighting_executes_pathtrace_and_returns_success() {
        use prismx_ir::{CameraSpec, LightSpec};
        let mut scene = SceneDocument::default();
        scene.camera = CameraSpec {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.5, 0.0],
            ..Default::default()
        };
        scene.lights.push(LightSpec::Directional {
            direction: [-0.4, -0.8, -0.4],
            color: [1.0, 0.96, 0.9],
            intensity: 4.5,
        });
        scene.materials.insert(
            "hero_mat".into(),
            MaterialSpec {
                base_color: [0.85, 0.3, 0.2, 1.0],
                roughness: 0.35,
                sheen: 0.3,
                ..Default::default()
            },
        );
        scene.objects.push(SceneObject {
            id: "hero".into(),
            geometry: GeometrySpec::Sphere {
                radius: 0.6,
                segments: 16,
                rings: 8,
            },
            material: Some("hero_mat".into()),
            transform: TransformSpec {
                position: [0.0, 0.6, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let mut state = SessionState::default();
        let code = dispatch_request(
            ProtocolRequest {
                magic: "PRMX".into(),
                version: 1,
                sdk_name: "test".into(),
                sdk_version: "0.1.0".into(),
                command: RuntimeCommand::InspectLighting {
                    scene: scene.clone(),
                    samples: 2,
                    width: 64,
                    height: 36,
                    backend: RenderBackend::Auto,
                },
            },
            &mut state,
        );
        assert_eq!(code, ExitCode::SUCCESS);

        // Also test SettlePhysics, BakePhysics, and InspectTimeline dispatch
        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane {
                width: 10.0,
                depth: 10.0,
            },
            is_static_support: true,
            ..Default::default()
        });
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::SettlePhysics {
                        scene: scene.clone(),
                        duration_s: 1.0,
                        substeps_per_sec: 120,
                        gravity: [0.0, -9.81, 0.0],
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::BakePhysics {
                        scene: scene.clone(),
                        duration_s: 0.5,
                        fps: 24.0,
                        substeps_per_sec: 120,
                        gravity: [0.0, -9.81, 0.0],
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::InspectTimeline {
                        scene,
                        start_frame: 0,
                        end_frame: Some(6),
                        fps: Some(24.0),
                        frame_step: 2,
                        ray_grid_width: 64,
                        ray_grid_height: 36,
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn runtime_m3_aovs_png16_video_manifest_and_preview_end_to_end() {
        use prismx_ir::{
            AnimationTrackSpec, CameraSpec, EasingSpec, Keyframe, LightSpec, RenderEngine,
            RenderVideoOptions,
        };
        let dir = tempfile::tempdir().unwrap();
        let mut scene = SceneDocument {
            id: "m3_rt_test".into(),
            width: 96,
            height: 64,
            environment: EnvironmentSpec::Transparent,
            camera: CameraSpec {
                position: [0.0, 2.0, 4.0],
                target: [0.0, 0.4, 0.0],
                ..Default::default()
            },
            ..Default::default()
        };
        scene.timeline.fps = 24.0;
        scene.timeline.duration_s = 0.25;
        scene.lights.push(LightSpec::Directional {
            direction: [-0.8, -0.7, 0.3],
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
        });
        scene.objects.push(SceneObject {
            id: "catcher".into(),
            geometry: GeometrySpec::Plane {
                width: 12.0,
                depth: 12.0,
            },
            is_static_support: true,
            is_shadow_catcher: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "hero".into(),
            geometry: GeometrySpec::Box {
                size: [0.8, 0.8, 0.8],
            },
            transform: TransformSpec {
                position: [0.0, 0.4, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.animations.push(AnimationTrackSpec::ObjectRotationDeg {
            object_id: "hero".into(),
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [0.0, 0.0, 0.0],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 0.25,
                    value: [0.0, 45.0, 0.0],
                    easing: EasingSpec::Linear,
                },
            ],
        });

        let mut state = SessionState::default();

        // 1. RenderStill Png16 + all 6 AOVs + framex_manifest.json
        let still_path = dir.path().join("still16.png");
        let still_code = dispatch_request(
            ProtocolRequest {
                magic: "PRMX".into(),
                version: 1,
                sdk_name: "test".into(),
                sdk_version: "0.1.0".into(),
                command: RuntimeCommand::RenderStill {
                    scene: scene.clone(),
                    options: RenderStillOptions {
                        engine: RenderEngine::PathTrace,
                        backend: RenderBackend::Cpu,
                        samples: 2,
                        max_bounces: 2,
                        format: OutputFormat::Png16,
                        aovs: vec![
                            AovPass::Beauty,
                            AovPass::Alpha,
                            AovPass::ShadowCatcher,
                            AovPass::Depth,
                            AovPass::Normal,
                            AovPass::ObjectId,
                        ],
                        write_manifest: true,
                        output_path: still_path.to_string_lossy().into_owned(),
                        ..Default::default()
                    },
                },
            },
            &mut state,
        );
        assert_eq!(still_code, ExitCode::SUCCESS);
        assert!(still_path.is_file());
        assert!(dir.path().join("still16_shadow_catcher.png").is_file());
        assert!(dir.path().join("still16_depth.png").is_file());
        assert!(dir.path().join("still16_object_id.png").is_file());
        assert!(dir.path().join("framex_manifest.json").is_file());

        // 2. RenderVideo MP4 + EXR AOV sequence + WebM Alpha + negative checks
        let mp4_path = dir.path().join("clip.mp4");
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::RenderVideo {
                        scene: scene.clone(),
                        options: RenderVideoOptions {
                            engine: RenderEngine::Raster,
                            backend: RenderBackend::Cpu,
                            format: VideoFormat::Mp4,
                            output_path: mp4_path.to_string_lossy().into_owned(),
                            start_frame: 0,
                            end_frame: Some(3),
                            fps: Some(24.0),
                            aovs: vec![AovPass::Depth, AovPass::ShadowCatcher],
                            aov_format: OutputFormat::Exr,
                            write_manifest: true,
                            ..Default::default()
                        },
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert!(mp4_path.is_file());
        assert!(dir.path().join("clip_aovs/depth/frame_0003.exr").is_file());
        assert!(dir.path().join("clip_aovs/framex_manifest.json").is_file());

        let webma_path = dir.path().join("clip_alpha.webm");
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::RenderVideo {
                        scene: scene.clone(),
                        options: RenderVideoOptions {
                            engine: RenderEngine::Raster,
                            backend: RenderBackend::Cpu,
                            format: VideoFormat::WebmAlpha,
                            output_path: webma_path.to_string_lossy().into_owned(),
                            start_frame: 0,
                            end_frame: Some(3),
                            fps: Some(24.0),
                            ..Default::default()
                        },
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert!(webma_path.is_file());

        let mut odd_scene = scene.clone();
        odd_scene.width = 95;
        assert_ne!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::RenderVideo {
                        scene: odd_scene,
                        options: RenderVideoOptions {
                            format: VideoFormat::Mp4,
                            output_path: dir.path().join("odd.mp4").to_string_lossy().into_owned(),
                            ..Default::default()
                        },
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );

        assert_ne!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::RenderVideo {
                        scene: scene.clone(),
                        options: RenderVideoOptions {
                            format: VideoFormat::SidecarVp9Alpha,
                            output_path: dir.path().join("sc.webm").to_string_lossy().into_owned(),
                            ffmpeg_path: Some("/nonexistent/prismx-ffmpeg-bin".into()),
                            ..Default::default()
                        },
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );

        // 3. StartPreview -> StopPreview lifecycle
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::StartPreview {
                        scene,
                        host: "127.0.0.1".into(),
                        port: 0,
                        engine: RenderEngine::Raster,
                        backend: RenderBackend::Cpu,
                    },
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert!(state.preview.is_some());
        assert_eq!(
            dispatch_request(
                ProtocolRequest {
                    magic: "PRMX".into(),
                    version: 1,
                    sdk_name: "test".into(),
                    sdk_version: "0.1.0".into(),
                    command: RuntimeCommand::StopPreview,
                },
                &mut state,
            ),
            ExitCode::SUCCESS
        );
        assert!(state.preview.is_none());
    }
}
