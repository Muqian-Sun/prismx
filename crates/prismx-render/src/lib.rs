pub mod cpu_pathtrace;
pub mod denoise;
pub mod gpu_pathtrace;
pub mod gpu_raster;
pub mod probe;
pub mod tonemap;

pub use cpu_pathtrace::HdrFrameBuffer;
pub use denoise::denoise_a_trous;
pub use gpu_raster::GpuContext;
pub use probe::{
    probe_host, resolve_execution_backend, AdapterSummary, HostProbeReport, RenderError,
    ResolvedBackend,
};
pub use tonemap::{apply_tonemap, hdr_to_rgba8, tonemap_aces, tonemap_agx};

use prismx_geom::{ResolvedObject, SessionAssetCache};
use prismx_ir::{RenderEngine, RenderStillOptions, SceneDocument};
use std::time::Instant;

pub struct RenderedFrame {
    pub hdr: HdrFrameBuffer,
    pub engine_used: RenderEngine,
    pub backend_used: String,
    pub gpu_device: Option<String>,
    pub elapsed_ms: f64,
}

pub fn render_hdr_frame(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    render_hdr_frame_with_options(scene, objects, options, false, cache, cached_gpu, cached_probe)
}

pub fn render_hdr_frame_with_gbuffer(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    cache: Option<&mut SessionAssetCache>,
    cached_gpu: Option<&mut Option<GpuContext>>,
    cached_probe: Option<&HostProbeReport>,
) -> Result<RenderedFrame, RenderError> {
    render_hdr_frame_with_options(scene, objects, options, true, cache, cached_gpu, cached_probe)
}

fn render_hdr_frame_with_options(
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    options: &RenderStillOptions,
    force_gbuffer: bool,
    cache: Option<&mut SessionAssetCache>,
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
    let need_gbuffer = force_gbuffer || (options.denoise && matches!(options.engine, RenderEngine::PathTrace));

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
            let hdr = gpu.render_hdr(scene, objects, cache)?;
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
                cache,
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
            transform: TransformSpec::default(),
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: true,
        });
        scene.objects.push(SceneObject {
            id: "gold_ball".into(),
            geometry: GeometrySpec::Sphere { radius: 0.5, segments: 32, rings: 16 },
            material: Some("gold".into()),
            transform: TransformSpec {
                position: [-0.8, 0.5, 0.0],
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        scene.objects.push(SceneObject {
            id: "glass_ball".into(),
            geometry: GeometrySpec::Sphere { radius: 0.45, segments: 32, rings: 16 },
            material: Some("glass".into()),
            transform: TransformSpec {
                position: [0.8, 0.45, 0.3],
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
        });
        scene.objects.push(SceneObject {
            id: "glb_crate".into(),
            geometry: GeometrySpec::Gltf {
                path: glb_path.to_string_lossy().into_owned(),
                node: None,
                up_axis: Default::default(),
            },
            material: None,
            transform: TransformSpec {
                position: [0.0, 0.35, -0.4],
                ..Default::default()
            },
            forward_axis: [0.0, 0.0, 1.0],
            visible: true,
            is_static_support: false,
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
}
