use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Write};
use std::process::ExitCode;

use prismx_encode::{write_exr, write_png};
use prismx_geom::{
    build_world_bvh, inspect_asset, resolve_scene_objects, GeomError, SessionAssetCache,
};
use prismx_inspect::{analyze_lighting, inspect_framing, inspect_spatial, inspect_timeline};
use prismx_ir::{
    decode_request, validate_scene, Diagnostic, OutputFormat, ProtocolRequest, RuntimeCommand,
    SceneDocument,
};
use prismx_physics::{bake_scene_physics, settle_scene, solve_scene_constraints, PhysicsError};
use prismx_render::{
    hdr_to_rgba8, probe_host, render_hdr_frame_with_gbuffer, render_scene_frame, GpuContext,
    HostProbeReport, RenderError,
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
}

#[derive(Default)]
struct SessionState {
    probe_cache: Option<HostProbeReport>,
    asset_cache: SessionAssetCache,
    gpu_ctx: Option<GpuContext>,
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
            let diags = validate_scene(&scene, true);
            if !diags.is_empty() {
                emit_error("VALIDATION_FAILED", "scene validation failed", diags);
                return ExitCode::from(1);
            }
            if state.probe_cache.is_none() {
                state.probe_cache = Some(probe_host());
            }
            let rendered = match render_scene_frame(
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

            let encode_res = match options.format {
                OutputFormat::Png => {
                    let rgba8 = hdr_to_rgba8(&rendered.hdr.rgba, options.tone_mapper);
                    write_png(
                        &options.output_path,
                        rendered.hdr.width,
                        rendered.hdr.height,
                        rgba8,
                    )
                }
                OutputFormat::Exr => write_exr(
                    &options.output_path,
                    rendered.hdr.width,
                    rendered.hdr.height,
                    &rendered.hdr.rgba,
                ),
            };
            if let Err(err) = encode_res {
                emit_error("ENCODE_FAILED", err.to_string(), Vec::new());
                return ExitCode::from(1);
            }

            emit_json_line(&RuntimeEvent::Result {
                ok: true,
                data: RenderStillResult {
                    output_path: options.output_path,
                    width: rendered.hdr.width,
                    height: rendered.hdr.height,
                    format: options.format,
                    engine_used: rendered.engine_used,
                    backend_used: rendered.backend_used,
                    gpu_device: rendered.gpu_device,
                    tone_mapper: options.tone_mapper,
                    elapsed_ms: rendered.elapsed_ms,
                },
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
}
