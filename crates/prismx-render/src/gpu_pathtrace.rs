use crate::cpu_pathtrace::{
    build_material_table, resolve_camera_optics, resolve_scene_env, HdrFrameBuffer,
};
use crate::gpu_raster::{env_uniform_values, pack_gpu_lights, upload_env_texture, GpuContext};
use crate::probe::RenderError;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use prismx_geom::{build_world_bvh, ResolvedObject, SessionAssetCache};
use prismx_ir::{AlignAxis, ProceduralTextureSpec, SceneDocument};
use wgpu::util::DeviceExt;

const BATCH_SPP: u32 = 8;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PathtraceUniforms {
    cam_pos: [f32; 4],
    cam_forward: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    env_solid: [f32; 4],
    env_zenith: [f32; 4],
    env_horizon: [f32; 4],
    env_ground: [f32; 4],
    misc_f: [f32; 4],
    dims: [u32; 4],
    counts: [u32; 4],
    counts2: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuTri {
    p0_obj: [f32; 4],
    p1_mat: [f32; 4],
    p2_pad: [f32; 4],
    n0_u0: [f32; 4],
    n1_v0: [f32; 4],
    n2_u1: [f32; 4],
    uv_tail: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GpuMaterial {
    base_color: [f32; 4],
    pbr0: [f32; 4],
    pbr1: [f32; 4],
    emissive_scale: [f32; 4],
    proc_a: [f32; 4],
    proc_b: [f32; 4],
    subsurf_col: [f32; 4],
    sheen_tint: [f32; 4],
}

pub struct PathtracePipelines {
    bgl_storage: wgpu::BindGroupLayout,
    bgl_env: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl PathtracePipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prismx_pathtrace_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pathtrace.wgsl").into()),
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_storage = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt_storage_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                ro_storage(4),
                rw_storage(5),
                rw_storage(6),
                rw_storage(7),
            ],
        });

        let bgl_env = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pt_env_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pt_layout"),
            bind_group_layouts: &[Some(&bgl_storage), Some(&bgl_env)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pt_compute_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            bgl_storage,
            bgl_env,
            pipeline,
        }
    }
}

pub fn render_gpu_pathtrace(
    ctx: &GpuContext,
    scene: &SceneDocument,
    objects: &[ResolvedObject],
    samples: u32,
    max_bounces: u32,
    seed: u64,
    indirect_clamp: f32,
    with_gbuffer: bool,
    cache: Option<&mut SessionAssetCache>,
) -> Result<HdrFrameBuffer, RenderError> {
    let width = scene.width;
    let height = scene.height;
    let total_spp = samples.max(1);
    let (materials, obj_mats, mat_map) = build_material_table(scene, objects)?;
    let bvh = build_world_bvh(objects, &mat_map);
    let env_map = resolve_scene_env(scene, cache)?;

    // Pack BVH2 nodes (exact 32B match to obvhs `small_bvh2_node::Bvh2Node`) and reorder tris
    let bvh_nodes = if bvh.bvh2.nodes.is_empty() {
        vec![obvhs::bvh2::node::Bvh2Node::default()]
    } else {
        bvh.bvh2.nodes.clone()
    };

    let mut gpu_tris: Vec<GpuTri> = if bvh.bvh2.primitive_indices.is_empty() {
        Vec::new()
    } else {
        bvh.bvh2
            .primitive_indices
            .iter()
            .map(|&orig_idx| {
                let t = &bvh.tris[orig_idx as usize];
                let mat_idx = obj_mats.get(t.object_idx as usize).copied().unwrap_or(0);
                GpuTri {
                    p0_obj: [t.p0[0], t.p0[1], t.p0[2], f32::from_bits(t.object_idx)],
                    p1_mat: [t.p1[0], t.p1[1], t.p1[2], f32::from_bits(mat_idx)],
                    p2_pad: [t.p2[0], t.p2[1], t.p2[2], 0.0],
                    n0_u0: [t.n0[0], t.n0[1], t.n0[2], t.uv0[0]],
                    n1_v0: [t.n1[0], t.n1[1], t.n1[2], t.uv0[1]],
                    n2_u1: [t.n2[0], t.n2[1], t.n2[2], t.uv1[0]],
                    uv_tail: [t.uv1[1], t.uv2[0], t.uv2[1], 0.0],
                }
            })
            .collect()
    };
    let tri_count = gpu_tris.len() as u32;
    if gpu_tris.is_empty() {
        gpu_tris.push(GpuTri::zeroed());
    }

    let mut gpu_mats: Vec<GpuMaterial> = materials
        .iter()
        .map(|m| {
            let (proc_kind, proc_scale, proc_a, proc_b) = match &m.procedural {
                Some(ProceduralTextureSpec::Checker {
                    color_a,
                    color_b,
                    scale,
                }) => (
                    1.0,
                    *scale,
                    [color_a[0], color_a[1], color_a[2], 1.0],
                    [color_b[0], color_b[1], color_b[2], 1.0],
                ),
                Some(ProceduralTextureSpec::Noise {
                    color_a,
                    color_b,
                    scale,
                    octaves,
                }) => (
                    2.0,
                    *scale,
                    [color_a[0], color_a[1], color_a[2], *octaves as f32],
                    [color_b[0], color_b[1], color_b[2], 1.0],
                ),
                Some(ProceduralTextureSpec::Gradient {
                    color_a,
                    color_b,
                    axis,
                }) => (
                    3.0,
                    1.0,
                    [color_a[0], color_a[1], color_a[2], 1.0],
                    [
                        color_b[0],
                        color_b[1],
                        color_b[2],
                        match axis {
                            AlignAxis::X => 0.0,
                            AlignAxis::Y => 1.0,
                            AlignAxis::Z => 2.0,
                        },
                    ],
                ),
                None => (0.0, 1.0, [0.0; 4], [0.0; 4]),
            };
            let subsurf = m.subsurface_color.unwrap_or([0.0, 0.0, 0.0]);
            GpuMaterial {
                base_color: m.base_color,
                pbr0: [m.metallic, m.roughness, m.clearcoat, m.transmission],
                pbr1: [m.ior, m.subsurface, m.sheen, proc_kind],
                emissive_scale: [m.emissive[0], m.emissive[1], m.emissive[2], proc_scale],
                proc_a,
                proc_b,
                subsurf_col: [
                    subsurf[0],
                    subsurf[1],
                    subsurf[2],
                    if m.subsurface_color.is_some() { 1.0 } else { 0.0 },
                ],
                sheen_tint: [m.sheen_tint[0], m.sheen_tint[1], m.sheen_tint[2], 0.0],
            }
        })
        .collect();
    if gpu_mats.is_empty() {
        gpu_mats.push(GpuMaterial::zeroed());
    }

    let (gpu_lights, light_count) = pack_gpu_lights(&scene.lights);

    let cam_pos = Vec3::from_array(scene.camera.position);
    let cam_target = Vec3::from_array(scene.camera.target);
    let cam_up_hint = Vec3::from_array(scene.camera.up).normalize_or_zero();
    let forward = (cam_target - cam_pos).normalize_or_zero();
    let right = forward.cross(cam_up_hint).normalize_or_zero();
    let up = right.cross(forward).normalize_or_zero();
    let aspect = width as f32 / height.max(1) as f32;
    let (fov_y_deg, focus_dist, lens_radius) = resolve_camera_optics(&scene.camera, objects);
    let tan_half_fov = (fov_y_deg.to_radians() * 0.5).tan();

    let (env_solid, env_zenith, env_horizon, env_ground, env_rot) =
        env_uniform_values(&scene.environment);

    let total_px = (width as usize) * (height as usize);
    let px_buf_bytes = (total_px * std::mem::size_of::<[f32; 4]>()) as u64;

    let uniform_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_uniform_buf"),
        size: std::mem::size_of::<PathtraceUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bvh_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt_bvh_nodes"),
        contents: bytemuck::cast_slice(&bvh_nodes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tri_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt_tris"),
        contents: bytemuck::cast_slice(&gpu_tris),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mat_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt_mats"),
        contents: bytemuck::cast_slice(&gpu_mats),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let light_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("pt_lights"),
        contents: bytemuck::cast_slice(&gpu_lights),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let accum_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_accum_hdr"),
        size: px_buf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // When G-Buffer is disabled, allocate minimal 16B dummy buffers for bindings 6 & 7
    let gbuf_bytes = if with_gbuffer { px_buf_bytes } else { 16 };
    let gbuf_ad_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_gbuf_ad"),
        size: gbuf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let gbuf_ni_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pt_gbuf_ni"),
        size: gbuf_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let env_view = upload_env_texture(&ctx.device, &ctx.queue, env_map.as_deref());
    let bg_storage = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pt_storage_bg"),
        layout: &ctx.pathtrace.bgl_storage,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: bvh_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: tri_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: mat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: light_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: accum_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gbuf_ad_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: gbuf_ni_buf.as_entire_binding(),
            },
        ],
    });
    let bg_env = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pt_env_bg"),
        layout: &ctx.pathtrace.bgl_env,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&env_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&ctx.linear_sampler),
            },
        ],
    });

    let seed_lo = (seed & 0xffff_ffff) as u32;
    let seed_hi = ((seed >> 32) & 0xffff_ffff) as u32;
    let wg_x = width.div_ceil(8);
    let wg_y = height.div_ceil(8);

    // TDR-safe batching: dispatch <= BATCH_SPP samples per queue submission
    let mut sample_offset = 0u32;
    while sample_offset < total_spp {
        let batch = (total_spp - sample_offset).min(BATCH_SPP);
        let uni = PathtraceUniforms {
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, scene.camera.near],
            cam_forward: [forward.x, forward.y, forward.z, scene.camera.far],
            cam_right: [right.x, right.y, right.z, tan_half_fov],
            cam_up: [up.x, up.y, up.z, aspect],
            env_solid,
            env_zenith,
            env_horizon,
            env_ground,
            misc_f: [env_rot, indirect_clamp, focus_dist, lens_radius],
            dims: [width, height, batch, sample_offset],
            counts: [tri_count, light_count, max_bounces.max(1), seed_lo],
            counts2: [seed_hi, total_spp, if with_gbuffer { 1 } else { 0 }, 0],
        };
        ctx.queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uni));

        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pt_batch_enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pt_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&ctx.pathtrace.pipeline);
            cpass.set_bind_group(0, &bg_storage, &[]);
            cpass.set_bind_group(1, &bg_env, &[]);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());

        sample_offset += batch;
    }

    // Readback final HDR buffer (+ optional G-Buffer)
    let read_vec4 = |src_buf: &wgpu::Buffer, label: &str| -> Result<Vec<[f32; 4]>, RenderError> {
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: px_buf_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pt_readback_enc"),
        });
        enc.copy_buffer_to_buffer(src_buf, 0, &staging, 0, px_buf_bytes);
        ctx.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderError::GpuError(format!("readback channel error: {e}")))?
            .map_err(|e| RenderError::GpuError(format!("readback map error: {e}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::GpuError(format!("get_mapped_range error: {e}")))?;
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    };

    let mut rgba = read_vec4(&accum_buf, "pt_readback_hdr")?;
    for px in &mut rgba {
        for c in 0..3 {
            if !px[c].is_finite() || px[c] < 0.0 {
                px[c] = 0.0;
            }
        }
        px[3] = if px[3].is_finite() { px[3].clamp(0.0, 1.0) } else { 1.0 };
    }

    let (albedo, normal, depth, object_ids) = if with_gbuffer {
        let ad = read_vec4(&gbuf_ad_buf, "pt_readback_ad")?;
        let ni = read_vec4(&gbuf_ni_buf, "pt_readback_ni")?;
        let mut g_alb = Vec::with_capacity(total_px);
        let mut g_nrm = Vec::with_capacity(total_px);
        let mut g_dep = Vec::with_capacity(total_px);
        let mut g_oid = Vec::with_capacity(total_px);
        for i in 0..total_px {
            g_alb.push([ad[i][0], ad[i][1], ad[i][2]]);
            g_dep.push(ad[i][3]);
            g_nrm.push([ni[i][0], ni[i][1], ni[i][2]]);
            g_oid.push(ni[i][3].to_bits());
        }
        (Some(g_alb), Some(g_nrm), Some(g_dep), Some(g_oid))
    } else {
        (None, None, None, None)
    };

    Ok(HdrFrameBuffer {
        width,
        height,
        rgba,
        albedo,
        normal,
        depth,
        object_ids,
        shadow_catcher: None,
    })
}
