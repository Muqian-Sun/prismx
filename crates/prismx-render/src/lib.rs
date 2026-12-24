pub mod aov;
pub mod cpu_pathtrace;
pub mod denoise;
pub mod gpu_pathtrace;
pub mod gpu_raster;
pub mod probe;
pub mod tonemap;

pub use aov::{
    build_object_id_legend, encode_aov_rgba16, encode_aov_rgba8, extract_aov_hdr,
    ObjectIdLegendEntry,
};
pub use cpu_pathtrace::HdrFrameBuffer;
pub use denoise::denoise_a_trous;
pub use gpu_raster::GpuContext;
pub use probe::{
    probe_host, resolve_execution_backend, AdapterSummary, HostProbeReport, RenderError,
    ResolvedBackend,
};
pub use tonemap::{apply_tonemap, hdr_to_rgba16, hdr_to_rgba8, tonemap_aces, tonemap_agx};

use prismx_geom::{resolve_scene_objects, ResolvedObject, SessionAssetCache};
use prismx_ir::{evaluate_scene_at, RenderEngine, RenderStillOptions, SceneDocument};
use prismx_physics::solve_scene_constraints;
use std::time::Instant;

pub struct RenderedFrame {
    pub hdr: HdrFrameBuffer,
    pub engine_used: RenderEngine,
    pub backend_used: String,
    pub gpu_device: Option<String>,
    pub elapsed_ms: f64,
}

pub struct ResolvedRenderResult {
    pub frame: RenderedFrame,
    pub evaluated_scene: SceneDocument,
    pub objects: Vec<ResolvedObject>,
}

pub fn render_hdr_frame(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    let want_gbuf = !options.aovs.is_empty();
    let want_sc = want_gbuf || scene.objects.iter().any(|o| o.is_shadow_catcher);
    render_hdr_frame_with_options(
        scene,
        objects,
        options,
        want_gbuf,
        want_sc,
        cache,
        cached_gpu,
        cached_probe,
    )
}

pub fn render_hdr_frame_with_gbuffer(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    let want_sc = scene.objects.iter().any(|o| o.is_shadow_catcher);
    render_hdr_frame_with_options(
        scene,
        objects,
        options,
        true,
        want_sc,
        cache,
        cached_gpu,
        cached_probe,
    )
}

/// Renders a scene at its requested timeline time / frame, including optional
/// multi-subframe shutter motion blur accumulation across keyframes & rigged glTF animations.
pub fn render_scene_frame(
    scene: &SceneDocument,
    options: &RenderStillOptions,
    cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    render_scene_frame_with_aovs(scene, options, cache, cached_gpu, cached_probe).map(|r| r.frame)
}

pub fn render_scene_frame_with_aovs(
    scene: &SceneDocument,
    options: &RenderStillOptions,
    mut cache: Option<&mut SessionAssetCache>,
    mut cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<ResolvedRenderResult, RenderError> {
    let t0 = Instant::now();
    let fps = scene.timeline.fps.max(1.0);
    let base_time = options
        .time_s
        .or_else(|| options.frame.map(|f| f as f32 / fps))
        .unwrap_or(0.0);

    let has_animation =
        !scene.animations.is_empty() || scene.objects.iter().any(|o| o.animation_clip.is_some());
    let subframes = options.motion_blur_subframes.clamp(1, 32);
    let shutter_s = (scene.camera.shutter_angle_deg.clamp(0.0, 360.0) / 360.0) / fps;
    let want_aovs = !options.aovs.is_empty() || options.write_manifest;
    let has_sc = want_aovs || scene.objects.iter().any(|o| o.is_shadow_catcher);

    if has_animation && subframes > 1 && shutter_s > 1e-5 {
        let mut sub_opts = options.clone();
        sub_opts.denoise = false;
        if matches!(options.engine, RenderEngine::PathTrace) {
            sub_opts.samples = (options.samples / subframes).max(1);
        }

        let mut accum_rgba: Option<Vec<[f32; 4]>> = None;
        let mut accum_sc: Option<Vec<f32>> = None;
        let mut last_gbuf_albedo = None;
        let mut last_gbuf_normal = None;
        let mut last_gbuf_depth = None;
        let mut last_gbuf_ids = None;
        let mut center_eval_scene = None;
        let mut center_objects = None;
        let mut engine_used = options.engine;
        let mut backend_used = String::new();
        let mut gpu_device = None;
        let center_idx = subframes / 2;

        for k in 0..subframes {
            let frac = (k as f32 + 0.5) / subframes as f32 - 0.5;
            let sample_t = (base_time + frac * shutter_s).max(0.0);
            let eval_scene = evaluate_scene_at(scene, sample_t);
            let mut objects = resolve_scene_objects(&eval_scene, cache.as_deref_mut())?;
            solve_scene_constraints(&eval_scene, &mut objects)
                .map_err(|e| RenderError::InvalidParam(e.to_string()))?;

            sub_opts.seed = options.seed.wrapping_add(k as u64 * 7919);
            let is_center = k == center_idx;
            let want_gbuf =
                (want_aovs || (options.denoise && matches!(options.engine, RenderEngine::PathTrace)))
                    && is_center;
            let sub_frame = render_hdr_frame_with_options(
                &eval_scene,
                &objects,
                &sub_opts,
                want_gbuf,
                has_sc,
                cache.as_deref_mut(),
                cached_gpu.as_deref_mut(),
                cached_probe,
            )?;

            engine_used = sub_frame.engine_used;
            backend_used = sub_frame.backend_used;
            gpu_device = sub_frame.gpu_device;

            match &mut accum_rgba {
                Some(acc) => {
                    for (dst, src) in acc.iter_mut().zip(sub_frame.hdr.rgba.iter()) {
                        dst[0] += src[0];
                        dst[1] += src[1];
                        dst[2] += src[2];
                        dst[3] += src[3];
                    }
                }
                None => {
                    accum_rgba = Some(sub_frame.hdr.rgba);
                }
            }
            if let Some(sc_sub) = sub_frame.hdr.shadow_catcher {
                match &mut accum_sc {
                    Some(acc) => {
                        for (dst, src) in acc.iter_mut().zip(sc_sub.iter()) {
                            *dst += *src;
                        }
                    }
                    None => accum_sc = Some(sc_sub),
                }
            }
            if is_center {
                center_eval_scene = Some(eval_scene);
                center_objects = Some(objects);
                if want_gbuf {
                    last_gbuf_albedo = sub_frame.hdr.albedo;
                    last_gbuf_normal = sub_frame.hdr.normal;
                    last_gbuf_depth = sub_frame.hdr.depth;
                    last_gbuf_ids = sub_frame.hdr.object_ids;
                }
            }
        }

        let inv_k = 1.0 / subframes as f32;
        let mut rgba = accum_rgba.unwrap_or_default();
        for px in &mut rgba {
            px[0] *= inv_k;
            px[1] *= inv_k;
            px[2] *= inv_k;
            px[3] *= inv_k;
        }
        if let Some(sc) = &mut accum_sc {
            for v in sc {
                *v *= inv_k;
            }
        }
        let mut hdr = HdrFrameBuffer {
            width: scene.width,
            height: scene.height,
            rgba,
            albedo: last_gbuf_albedo,
            normal: last_gbuf_normal,
            depth: last_gbuf_depth,
            object_ids: last_gbuf_ids,
            shadow_catcher: accum_sc,
        };
        if options.denoise && matches!(options.engine, RenderEngine::PathTrace) {
            denoise_a_trous(&mut hdr, options.denoise_iterations);
        }
        return Ok(ResolvedRenderResult {
            frame: RenderedFrame {
                hdr,
                engine_used,
                backend_used,
                gpu_device,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            },
            evaluated_scene: center_eval_scene.unwrap_or_else(|| scene.clone()),
            objects: center_objects.unwrap_or_default(),
        });
    }

    let eval_scene = if options.time_s.is_some() || options.frame.is_some() || has_animation {
        evaluate_scene_at(scene, base_time)
    } else {
        scene.clone()
    };
    let mut objects = resolve_scene_objects(&eval_scene, cache.as_deref_mut())?;
    solve_scene_constraints(&eval_scene, &mut objects)
        .map_err(|e| RenderError::InvalidParam(e.to_string()))?;

    let frame = render_hdr_frame_with_options(
        &eval_scene,
        &objects,
        options,
        want_aovs,
        has_sc,
        cache,
        cached_gpu,
        cached_probe,
    )?;
    Ok(ResolvedRenderResult {
        frame,
        evaluated_scene: eval_scene,
        objects,
    })
}

fn render_hdr_frame_with_options(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    force_gbuffer: bool,
    force_shadow_catcher: bool,
    mut cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    let t0 = Instant::now();
    let owned_probe;
    let probe = match cached_probe {
        Some(p) => p,
        None => {
            owned_probe = probe_host();
            &owned_probe
        }
    };

    let resolved_backend = resolve_execution_backend(options.backend, probe)?;
    let need_gbuffer =
        force_gbuffer || (options.denoise && matches!(options.engine, RenderEngine::PathTrace));
    let need_sc = force_shadow_catcher || scene.objects.iter().any(|o| o.is_shadow_catcher);

    match (options.engine, resolved_backend) {
        (RenderEngine::Raster, ResolvedBackend::Gpu) => {
            let ctx_slot;
            let gpu = match cached_gpu {
                Some(slot) => {
                    if slot.is_none() {
                        *slot = Some(GpuContext::init()?);
                    }
                    slot.as_ref().unwrap()
                }
                None => {
                    ctx_slot = GpuContext::init()?;
                    &ctx_slot
                }
            };
            let mut hdr = gpu.render_hdr(scene, objects, cache.as_deref_mut())?;
            cpu_pathtrace::populate_primary_aovs_and_shadow_catcher(
                scene,
                objects,
                &mut hdr,
                need_gbuffer,
                need_sc,
            )?;
            Ok(RenderedFrame {
                hdr,
                engine_used: RenderEngine::Raster,
                backend_used: gpu.backend_name.clone(),
                gpu_device: Some(gpu.adapter_name.clone()),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        (RenderEngine::PathTrace, ResolvedBackend::Gpu) => {
            let ctx_slot;
            let gpu = match cached_gpu {
                Some(slot) => {
                    if slot.is_none() {
                        *slot = Some(GpuContext::init()?);
                    }
                    slot.as_ref().unwrap()
                }
                None => {
                    ctx_slot = GpuContext::init()?;
                    &ctx_slot
                }
            };
            let mut hdr = gpu_pathtrace::render_gpu_pathtrace(
                gpu,
                scene,
                objects,
                options.samples,
                options.max_bounces,
                options.seed,
                options.indirect_clamp,
                need_gbuffer,
                cache.as_deref_mut(),
            )?;
            cpu_pathtrace::populate_primary_aovs_and_shadow_catcher(
                scene,
                objects,
                &mut hdr,
                need_gbuffer,
                need_sc,
            )?;
            if options.denoise {
                denoise_a_trous(&mut hdr, options.denoise_iterations);
            }
            Ok(RenderedFrame {
                hdr,
                engine_used: RenderEngine::PathTrace,
                backend_used: gpu.backend_name.clone(),
                gpu_device: Some(gpu.adapter_name.clone()),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
        (engine, ResolvedBackend::Cpu) => {
            let mut hdr = cpu_pathtrace::render_cpu(
                scene,
                objects,
                engine,
                options.samples,
                options.max_bounces,
                options.seed,
                options.indirect_clamp,
                need_gbuffer,
                cache,
            )?;
            if options.denoise && matches!(engine, RenderEngine::PathTrace) {
                denoise_a_trous(&mut hdr, options.denoise_iterations);
            }
            Ok(RenderedFrame {
                hdr,
                engine_used: engine,
                backend_used: "cpu".to_string(),
                gpu_device: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_encode::{write_exr, write_png};
    use prismx_geom::resolve_scene_objects;
    use prismx_ir::{
        CameraSpec, EnvironmentSpec, GeometrySpec, LightSpec, MaterialSpec, OutputFormat,
        RenderBackend, SceneObject, ToneMapper, TransformSpec,
    };

    fn write_test_glb_box(path: &std::path::Path, half: f32) {
        let p: Vec<[f32; 3]> = vec![
            [-half, -half, half], [half, -half, half], [half, half, half], [-half, half, half],
            [half, -half, -half], [-half, -half, -half], [-half, half, -half], [half, half, -half],
        ];
        let idx: Vec<u16> = vec![
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            1, 4, 7, 1, 7, 2,
            5, 0, 3, 5, 3, 6,
            3, 2, 7, 3, 7, 6,
            5, 4, 1, 5, 1, 0,
        ];
        let mut bin = Vec::new();
        for v in &p {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let idx_offset = bin.len();
        for i in &idx {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0, "name": "GlbCrate" }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": p.len() * 12, "target": 34962 },
                { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx.len() * 2, "target": 34963 }
            ],
            "accessors": [
                {
                    "bufferView": 0, "componentType": 5126, "count": p.len(), "type": "VEC3",
                    "min": [-half, -half, -half], "max": [half, half, half]
                },
                { "bufferView": 1, "componentType": 5123, "count": idx.len(), "type": "SCALAR" }
            ]
        });
        let mut jb = serde_json::to_vec(&json).unwrap();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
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
    fn dual_track_renders_glb_and_pbr_to_png_and_linear_hdr_exr() {
        let dir = tempfile::tempdir().unwrap();
        let glb_path = dir.path().join("crate.glb");
        write_test_glb_box(&glb_path, 0.35);

        let mut scene = SceneDocument {
            id: "dual_track_test".into(),
            width: 320,
            height: 180,
            environment: EnvironmentSpec::Gradient {
                zenith: [0.35, 0.55, 0.95],
                horizon: [0.85, 0.88, 0.95],
                ground: [0.15, 0.14, 0.12],
            },
            camera: CameraSpec {
                position: [2.4, 1.8, 3.6],
                target: [0.0, 0.4, 0.0],
                fov_y_deg: 45.0,
                ..Default::default()
            },
            ..Default::default()
        };
        scene.lights.push(LightSpec::Directional {
            direction: [-0.6, -1.0, -0.4],
            color: [1.0, 0.96, 0.9],
            intensity: 4.5,
        });
        scene.lights.push(LightSpec::Area {
            position: [1.8, 2.2, 1.5],
            target: [0.0, 0.4, 0.0],
            width: 1.2,
            height: 1.2,
            color: [1.0, 0.98, 0.92],
            intensity: 6.0,
        });
        scene.materials.insert(
            "gold".into(),
            MaterialSpec {
                base_color: [0.95, 0.72, 0.25, 1.0],
                metallic: 0.95,
                roughness: 0.18,
                ..Default::default()
            },
        );
        scene.materials.insert(
            "glass".into(),
            MaterialSpec {
                base_color: [0.85, 0.96, 1.0, 1.0],
                metallic: 0.0,
                roughness: 0.05,
                ior: 1.5,
                transmission: 0.95,
                ..Default::default()
            },
        );
        scene.materials.insert(
            "floor".into(),
            MaterialSpec {
                base_color: [0.35, 0.37, 0.42, 1.0],
                metallic: 0.0,
                roughness: 0.7,
                ..Default::default()
            },
        );

        scene.objects.push(SceneObject {
            id: "floor".into(),
            geometry: GeometrySpec::Plane { width: 10.0, depth: 10.0 },
            material: Some("floor".into()),
            is_static_support: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "gold_ball".into(),
            geometry: GeometrySpec::Sphere { radius: 0.5, segments: 32, rings: 16 },
            material: Some("gold".into()),
            transform: TransformSpec {
                position: [-0.8, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "glass_ball".into(),
            geometry: GeometrySpec::Sphere { radius: 0.45, segments: 32, rings: 16 },
            material: Some("glass".into()),
            transform: TransformSpec {
                position: [0.8, 0.45, 0.3],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "glb_crate".into(),
            geometry: GeometrySpec::Gltf {
                path: glb_path.to_string_lossy().into_owned(),
                node: None,
                up_axis: Default::default(),
            },
            transform: TransformSpec {
                position: [0.0, 0.35, -0.4],
                ..Default::default()
            },
            ..Default::default()
        });

        let resolved = resolve_scene_objects(&scene, None).unwrap();
        let probe = probe_host();

        // 1. CPU PathTrace track -> verify PNG + HDR EXR with values > 1.0 and zero NaN
        let pt_opts = RenderStillOptions {
            engine: RenderEngine::PathTrace,
            backend: RenderBackend::Cpu,
            samples: 8,
            max_bounces: 5,
            seed: 42,
            indirect_clamp: 10.0,
            denoise: true,
            denoise_iterations: 2,
            tone_mapper: ToneMapper::AgX,
            format: OutputFormat::Exr,
            output_path: dir.path().join("pt.exr").to_string_lossy().into_owned(),
            ..Default::default()
        };
        let pt_res = render_hdr_frame(&scene, &resolved, &pt_opts, None, None, Some(&probe)).unwrap();
        assert_eq!(pt_res.backend_used, "cpu");
        assert!(pt_res.hdr.rgba.iter().all(|px| px.iter().all(|v| v.is_finite())));
        let max_hdr = pt_res
            .hdr
            .rgba
            .iter()
            .flat_map(|px| px[..3].iter().copied())
            .fold(0.0f32, f32::max);
        assert!(max_hdr > 1.0, "expected linear HDR highlights > 1.0, got {max_hdr}");
        write_exr(&pt_opts.output_path, pt_res.hdr.width, pt_res.hdr.height, &pt_res.hdr.rgba).unwrap();
        let pt_png = dir.path().join("pt.png");
        write_png(&pt_png, pt_res.hdr.width, pt_res.hdr.height, hdr_to_rgba8(&pt_res.hdr.rgba, ToneMapper::AgX)).unwrap();
        assert!(pt_png.is_file());

        // 2. Hardware GPU Raster + GPU Compute PathTrace (if GPU present on this machine/runner)
        if probe.gpu_available {
            let raster_opts = RenderStillOptions {
                engine: RenderEngine::Raster,
                backend: RenderBackend::Gpu,
                samples: 1,
                max_bounces: 1,
                seed: 0,
                indirect_clamp: 10.0,
                denoise: false,
                denoise_iterations: 3,
                tone_mapper: ToneMapper::AgX,
                format: OutputFormat::Png,
                output_path: dir.path().join("gpu.png").to_string_lossy().into_owned(),
                ..Default::default()
            };
            let gpu_res = render_hdr_frame(&scene, &resolved, &raster_opts, None, None, Some(&probe)).unwrap();
            assert_eq!(gpu_res.backend_used, probe.gpu_backend.clone().unwrap());
            let rgba8 = hdr_to_rgba8(&gpu_res.hdr.rgba, ToneMapper::AgX);
            let distinct_colors: std::collections::HashSet<[u8; 3]> =
                rgba8.chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
            assert!(distinct_colors.len() > 200, "GPU raster appears blank: distinct={}", distinct_colors.len());
            write_png(&raster_opts.output_path, gpu_res.hdr.width, gpu_res.hdr.height, rgba8).unwrap();

            let gpu_pt_opts = RenderStillOptions {
                engine: RenderEngine::PathTrace,
                backend: RenderBackend::Gpu,
                samples: 12,
                max_bounces: 5,
                seed: 7,
                indirect_clamp: 10.0,
                denoise: true,
                denoise_iterations: 3,
                tone_mapper: ToneMapper::AgX,
                format: OutputFormat::Png,
                output_path: dir.path().join("gpu_pt.png").to_string_lossy().into_owned(),
                ..Default::default()
            };
            let gpu_pt_res = render_hdr_frame(&scene, &resolved, &gpu_pt_opts, None, None, Some(&probe)).unwrap();
            assert_eq!(gpu_pt_res.backend_used, probe.gpu_backend.clone().unwrap());
            assert!(gpu_pt_res.hdr.rgba.iter().all(|px| px.iter().all(|v| v.is_finite())));
            let pt_rgba8 = hdr_to_rgba8(&gpu_pt_res.hdr.rgba, ToneMapper::AgX);
            let pt_distinct: std::collections::HashSet<[u8; 3]> =
                pt_rgba8.chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
            assert!(pt_distinct.len() > 200, "GPU PathTrace appears blank: distinct={}", pt_distinct.len());
            write_png(&gpu_pt_opts.output_path, gpu_pt_res.hdr.width, gpu_pt_res.hdr.height, pt_rgba8).unwrap();
        }
    }

    #[test]
    fn dof_motion_blur_and_gpu_instancing_render_correctly() {
        use prismx_ir::{AnimationTrackSpec, ArrayPatternSpec, EasingSpec, Keyframe};

        let mut scene = SceneDocument {
            width: 128,
            height: 72,
            camera: CameraSpec {
                position: [0.0, 0.8, 3.2],
                target: [0.0, 0.5, 0.0],
                focal_length_mm: Some(50.0),
                f_stop: Some(1.4),
                focus_target_id: Some("bg".into()),
                shutter_angle_deg: 180.0,
                ..Default::default()
            },
            ..Default::default()
        };
        scene.lights.push(LightSpec::Directional {
            direction: [-0.5, -1.0, -0.4],
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
        });
        scene.materials.insert(
            "red".into(),
            MaterialSpec {
                base_color: [0.95, 0.15, 0.15, 1.0],
                roughness: 0.4,
                ..Default::default()
            },
        );
        // Foreground fast-moving box + background Grid array (16 instances)
        scene.objects.push(SceneObject {
            id: "fg".into(),
            geometry: GeometrySpec::Box {
                size: [0.6, 0.6, 0.6],
            },
            material: Some("red".into()),
            transform: TransformSpec {
                position: [0.0, 0.5, 1.8],
                ..Default::default()
            },
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "bg".into(),
            geometry: GeometrySpec::Box {
                size: [0.3, 0.3, 0.3],
            },
            transform: TransformSpec {
                position: [-0.6, 0.5, -0.5],
                ..Default::default()
            },
            array_pattern: Some(ArrayPatternSpec::Grid {
                count_x: 4,
                count_y: 2,
                count_z: 2,
                spacing: [0.4, 0.4, 0.4],
            }),
            ..Default::default()
        });
        scene.animations.push(AnimationTrackSpec::ObjectPosition {
            object_id: "fg".into(),
            keyframes: vec![
                Keyframe {
                    time_s: 0.0,
                    value: [-1.5, 0.5, 1.8],
                    easing: EasingSpec::Linear,
                },
                Keyframe {
                    time_s: 1.0,
                    value: [1.5, 0.5, 1.8],
                    easing: EasingSpec::Linear,
                },
            ],
        });

        let blur_opts = RenderStillOptions {
            engine: RenderEngine::PathTrace,
            backend: RenderBackend::Cpu,
            samples: 8,
            max_bounces: 2,
            time_s: Some(0.5),
            motion_blur_subframes: 4,
            ..Default::default()
        };
        let blur_frame = render_scene_frame(&scene, &blur_opts, None, None, None).unwrap();
        assert_eq!(blur_frame.hdr.rgba.len(), 128 * 72);

        let static_opts = RenderStillOptions {
            motion_blur_subframes: 1,
            ..blur_opts.clone()
        };
        let static_frame = render_scene_frame(&scene, &static_opts, None, None, None).unwrap();
        let diff: f32 = blur_frame
            .hdr
            .rgba
            .iter()
            .zip(static_frame.hdr.rgba.iter())
            .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
            .sum();
        assert!(diff > 5.0, "expected motion blur to diverge from 1-subframe render, diff={diff}");

        let probe = probe_host();
        if probe.gpu_available {
            let gpu_inst_opts = RenderStillOptions {
                engine: RenderEngine::Raster,
                backend: RenderBackend::Gpu,
                time_s: Some(0.5),
                motion_blur_subframes: 1,
                ..Default::default()
            };
            let inst_res = render_scene_frame(&scene, &gpu_inst_opts, None, None, Some(&probe)).unwrap();
            assert!(inst_res.hdr.rgba.iter().all(|p| p.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn shadow_catcher_and_aovs_render_accurately() {
        use prismx_ir::AovPass;
        let mut scene = SceneDocument {
            width: 120,
            height: 80,
            environment: EnvironmentSpec::Transparent,
            camera: CameraSpec {
                position: [0.0, 2.2, 4.0],
                target: [0.0, 0.3, 0.0],
                ..Default::default()
            },
            ..Default::default()
        };
        scene.lights.push(LightSpec::Directional {
            direction: [-0.8, -0.7, 0.35],
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
        });
        scene.materials.insert(
            "matte_white".into(),
            MaterialSpec {
                base_color: [0.9, 0.9, 0.9, 1.0],
                roughness: 0.8,
                ..Default::default()
            },
        );
        scene.objects.push(SceneObject {
            id: "catcher".into(),
            geometry: GeometrySpec::Plane {
                width: 12.0,
                depth: 12.0,
            },
            material: Some("matte_white".into()),
            is_static_support: true,
            is_shadow_catcher: true,
            ..Default::default()
        });
        scene.objects.push(SceneObject {
            id: "hero".into(),
            geometry: GeometrySpec::Box {
                size: [0.9, 0.9, 0.9],
            },
            material: Some("matte_white".into()),
            transform: TransformSpec {
                position: [0.0, 0.45, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let opts = RenderStillOptions {
            engine: RenderEngine::PathTrace,
            backend: RenderBackend::Cpu,
            samples: 4,
            max_bounces: 2,
            aovs: vec![
                AovPass::Beauty,
                AovPass::Alpha,
                AovPass::ShadowCatcher,
                AovPass::Depth,
                AovPass::Normal,
                AovPass::ObjectId,
            ],
            ..Default::default()
        };
        let resolved = render_scene_frame_with_aovs(&scene, &opts, None, None, None).unwrap();
        let hdr = &resolved.frame.hdr;
        let objs = &resolved.objects;
        let w = hdr.width as usize;

        // Sky top corner must have alpha == 0 and Beauty black
        assert_eq!(hdr.rgba[0][3], 0.0);
        // Unoccluded far right floor corner (row 65, col 115) must have shadow_alpha < 0.05
        let sc = hdr.shadow_catcher.as_ref().unwrap();
        let lit_floor_px = 65 * w + 115;
        assert!(sc[lit_floor_px] < 0.05, "lit floor had shadow {}", sc[lit_floor_px]);
        // Center hero pixel must have hero depth close to camera->hero distance (~3.8..4.5m) and alpha == 1
        let depth_exr = extract_aov_hdr(hdr, AovPass::Depth, objs, 0.05, 20.0, true);
        let norm_exr = extract_aov_hdr(hdr, AovPass::Normal, objs, 0.05, 20.0, true);
        let oid_exr = extract_aov_hdr(hdr, AovPass::ObjectId, objs, 0.05, 20.0, true);
        let center_px = 38 * w + 60;
        let hero_idx1 = (objs.iter().position(|o| o.id == "hero").unwrap() as f32) + 1.0;
        assert!((oid_exr[center_px][0] - hero_idx1).abs() < 1e-4, "center oid={:?}", oid_exr[center_px]);
        assert!(depth_exr[center_px][0] > 3.0 && depth_exr[center_px][0] < 5.0);
        let n_len = (norm_exr[center_px][0].powi(2)
            + norm_exr[center_px][1].powi(2)
            + norm_exr[center_px][2].powi(2))
        .sqrt();
        assert!((n_len - 1.0).abs() < 0.02);

        // Shadow cast towards (-X, +Z) must have shadow_alpha > 0.25
        let max_sc = sc.iter().copied().fold(0.0f32, f32::max);
        assert!(max_sc > 0.25, "expected shadow catcher alpha > 0.25, max={max_sc}");
        // Interior shadowed pixel must carry alpha == shadow_alpha and zero RGB color leak
        let sh_idx = sc.iter().position(|&v| v > 0.9).unwrap();
        assert!((hdr.rgba[sh_idx][3] - sc[sh_idx]).abs() < 1e-4);
        assert!(hdr.rgba[sh_idx][0] == 0.0 && hdr.rgba[sh_idx][1] == 0.0 && hdr.rgba[sh_idx][2] == 0.0);

        // Also check GPU raster path with ShadowCatcher produces non-empty shadow when GPU present
        let probe = probe_host();
        if probe.gpu_available {
            let gpu_opts = RenderStillOptions {
                engine: RenderEngine::Raster,
                backend: RenderBackend::Gpu,
                aovs: vec![AovPass::ShadowCatcher, AovPass::Depth, AovPass::ObjectId],
                ..Default::default()
            };
            let gpu_res = render_scene_frame_with_aovs(&scene, &gpu_opts, None, None, Some(&probe)).unwrap();
            let gsc = gpu_res.frame.hdr.shadow_catcher.as_ref().unwrap();
            let gmax = gsc.iter().copied().fold(0.0f32, f32::max);
            assert!(gmax > 0.25, "expected GPU raster shadow catcher alpha > 0.25, max={gmax}");
        }
    }
}
