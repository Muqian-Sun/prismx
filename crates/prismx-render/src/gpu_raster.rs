use crate::cpu_pathtrace::{build_material_table, resolve_scene_env, HdrFrameBuffer};
use crate::gpu_pathtrace::PathtracePipelines;
use crate::probe::RenderError;
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Vec3};
use half::f16;
use prismx_geom::{EnvMap, ResolvedObject, SessionAssetCache};
use prismx_ir::{AlignAxis, EnvironmentSpec, LightSpec, ProceduralTextureSpec, SceneDocument};
use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADOW_SIZE: u32 = 2048;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct VertexGpu {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GlobalsUniform {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    shadow_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    env_solid: [f32; 4],
    env_zenith: [f32; 4],
    env_horizon: [f32; 4],
    env_ground: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ObjectDataGpu {
    model: [[f32; 4]; 4],
    normal_mat_0: [f32; 4],
    normal_mat_1: [f32; 4],
    normal_mat_2: [f32; 4],
    base_color: [f32; 4],
    pbr_params: [f32; 4],
    emissive: [f32; 4],
    proc_params0: [f32; 4], // x = proc_kind, y = proc_scale, z = octaves, w = axis
    proc_a: [f32; 4],
    proc_b: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct GpuLight {
    pos_or_dir: [f32; 4],
    target_or_extra: [f32; 4],
    color_intensity: [f32; 4],
    cone_params: [f32; 4],
}

pub struct GpuContext {
    pub adapter_name: String,
    pub backend_name: String,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    globals_bgl: wgpu::BindGroupLayout,
    env_shadow_bgl: wgpu::BindGroupLayout,
    tex_bgl: wgpu::BindGroupLayout,
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    main_pipeline: wgpu::RenderPipeline,
    pub(crate) pathtrace: PathtracePipelines,
    fallback_tex_bg: wgpu::BindGroup,
    pub(crate) linear_sampler: wgpu::Sampler,
    shadow_sampler: wgpu::Sampler,
}

impl GpuContext {
    pub fn init() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(
            instance.enumerate_adapters(wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::DX12),
        );
        let adapter = adapters
            .into_iter()
            .find(|a| {
                let info = a.get_info();
                info.backend != wgpu::Backend::Noop
                    && matches!(
                        info.device_type,
                        wgpu::DeviceType::DiscreteGpu
                            | wgpu::DeviceType::IntegratedGpu
                            | wgpu::DeviceType::VirtualGpu
                    )
            })
            .ok_or_else(|| RenderError::GpuUnavailable("no hardware GPU adapter found".into()))?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = match info.backend {
            wgpu::Backend::Metal => "metal",
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Dx12 => "dx12",
            _ => "gpu",
        }
        .to_string();

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("prismx_device"),
            ..Default::default()
        }))
        .map_err(|e| RenderError::GpuError(format!("request_device failed: {e}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prismx_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/pbr.wgsl").into()),
        });

        let globals_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let env_shadow_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("env_shadow_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let main_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("main_layout"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&env_shadow_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky_layout"),
            bind_group_layouts: &[Some(&globals_bgl), Some(&env_shadow_bgl)],
            immediate_size: 0,
        });
        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_layout"),
            bind_group_layouts: &[Some(&globals_bgl)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout.clone())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&sky_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let main_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("main_pbr_pipeline"),
            layout: Some(&main_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_sampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let white_tex = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("white_1x1"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &[255, 255, 255, 255],
        );
        let white_view = white_tex.create_view(&Default::default());
        let fallback_tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fallback_tex_bg"),
            layout: &tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&white_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
            ],
        });

        let pathtrace = PathtracePipelines::new(&device);

        Ok(Self {
            adapter_name,
            backend_name,
            device,
            queue,
            globals_bgl,
            env_shadow_bgl,
            tex_bgl,
            shadow_pipeline,
            sky_pipeline,
            main_pipeline,
            pathtrace,
            fallback_tex_bg,
            linear_sampler,
            shadow_sampler,
        })
    }

    pub fn render_hdr(
        &self,
        scene: &SceneDocument,
        objects: &[ResolvedObject],
        cache: Option<&mut SessionAssetCache>,
    ) -> Result<HdrFrameBuffer, RenderError> {
        let width = scene.width;
        let height = scene.height;
        let (materials, obj_mats, _) = build_material_table(scene, objects)?;
        let env_map = resolve_scene_env(scene, cache)?;

        // Compute directional light shadow matrix (covers scene world bounds cleanly)
        let mut scene_min = Vec3::splat(f32::INFINITY);
        let mut scene_max = Vec3::splat(f32::NEG_INFINITY);
        for o in objects.iter().filter(|o| o.visible) {
            scene_min = scene_min.min(Vec3::from_array(o.world_aabb.min));
            scene_max = scene_max.max(Vec3::from_array(o.world_aabb.max));
        }
        if !scene_min.is_finite() {
            scene_min = Vec3::splat(-5.0);
            scene_max = Vec3::splat(5.0);
        }
        let scene_center = (scene_min + scene_max) * 0.5;
        let scene_radius = ((scene_max - scene_min).length() * 0.6).max(3.0);

        let first_dir = scene.lights.iter().find_map(|l| match l {
            LightSpec::Directional { direction, .. } => Some(Vec3::from_array(*direction).normalize_or_zero()),
            _ => None,
        });
        let (has_shadow, shadow_vp) = if let Some(d) = first_dir {
            let up_hint = if d.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
            let light_pos = scene_center - d * (scene_radius * 2.5);
            let lv = glam::camera::rh::view::look_at_mat4(light_pos, scene_center, up_hint);
            let lp = glam::camera::rh::proj::directx::orthographic(
                -scene_radius,
                scene_radius,
                -scene_radius,
                scene_radius,
                0.1,
                scene_radius * 6.0,
            );
            (1.0f32, lp * lv)
        } else {
            (0.0f32, Mat4::IDENTITY)
        };

        let aspect = width as f32 / height.max(1) as f32;
        let view = scene.camera.view_matrix();
        let proj = scene.camera.projection_matrix(aspect);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let (env_solid, env_zenith, env_horizon, env_ground, env_rot) =
            env_uniform_values(&scene.environment);

        let globals = GlobalsUniform {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            shadow_view_proj: shadow_vp.to_cols_array_2d(),
            cam_pos: [
                scene.camera.position[0],
                scene.camera.position[1],
                scene.camera.position[2],
                1.0,
            ],
            env_solid,
            env_zenith,
            env_horizon,
            env_ground,
            misc: [env_rot, scene.lights.len() as f32, has_shadow, 0.0],
        };

        let globals_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("globals_buf"),
                contents: bytemuck::bytes_of(&globals),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // Build per-object GPU buffers and batch instanced groups into single draw calls
        struct MeshBuffers {
            vb: wgpu::Buffer,
            ib: wgpu::Buffer,
            idx_count: u32,
            obj_idx: u32,
            instance_count: u32,
            group_id: Option<String>,
            tex_bg_key: Option<usize>,
        }

        let mut gpu_objects = Vec::with_capacity(objects.len().max(1));
        let mut meshes: Vec<MeshBuffers> = Vec::new();
        let mut tex_bind_groups: Vec<wgpu::BindGroup> = Vec::new();
        let mut tex_ptr_map: HashMap<usize, usize> = HashMap::new();

        for obj in objects {
            let mat_idx = obj_mats.get(obj.index).copied().unwrap_or(0) as usize;
            let mat = materials.get(mat_idx).unwrap_or(&materials[0]);
            let normal_mat = Mat3::from_mat4(obj.model_matrix).inverse().transpose();

            let (proc_kind, proc_scale, octs, axis, pa, pb) = match &mat.procedural {
                Some(ProceduralTextureSpec::Checker { color_a, color_b, scale }) => {
                    (1.0, *scale, 1.0, 1.0, [color_a[0], color_a[1], color_a[2], 0.0], [color_b[0], color_b[1], color_b[2], 0.0])
                }
                Some(ProceduralTextureSpec::Noise { color_a, color_b, scale, octaves }) => {
                    (2.0, *scale, *octaves as f32, 1.0, [color_a[0], color_a[1], color_a[2], 0.0], [color_b[0], color_b[1], color_b[2], 0.0])
                }
                Some(ProceduralTextureSpec::Gradient { color_a, color_b, axis }) => {
                    let ax = match axis { AlignAxis::X => 0.0, AlignAxis::Y => 1.0, AlignAxis::Z => 2.0 };
                    (3.0, 1.0, 1.0, ax, [color_a[0], color_a[1], color_a[2], 0.0], [color_b[0], color_b[1], color_b[2], 0.0])
                }
                None => (0.0, 1.0, 1.0, 1.0, [0.0; 4], [0.0; 4]),
            };

            let obj_gpu = ObjectDataGpu {
                model: obj.model_matrix.to_cols_array_2d(),
                normal_mat_0: [normal_mat.x_axis.x, normal_mat.x_axis.y, normal_mat.x_axis.z, 0.0],
                normal_mat_1: [normal_mat.y_axis.x, normal_mat.y_axis.y, normal_mat.y_axis.z, 0.0],
                normal_mat_2: [normal_mat.z_axis.x, normal_mat.z_axis.y, normal_mat.z_axis.z, 0.0],
                base_color: mat.base_color,
                pbr_params: [mat.metallic, mat.roughness, mat.clearcoat, mat.transmission],
                emissive: [mat.emissive[0], mat.emissive[1], mat.emissive[2], 0.0],
                proc_params0: [proc_kind, proc_scale, octs, axis],
                proc_a: pa,
                proc_b: pb,
            };
            let inst_idx = gpu_objects.len() as u32;
            gpu_objects.push(obj_gpu);

            if !obj.visible || obj.local_mesh.indices.is_empty() {
                continue;
            }

            // Hardware GPU instancing: objects in an array/instances group share identical geometry & material
            if let (Some(gid), Some(last)) = (&obj.instance_group_id, meshes.last_mut()) {
                if last.group_id.as_deref() == Some(gid.as_str())
                    && inst_idx == last.obj_idx + last.instance_count
                {
                    last.instance_count += 1;
                    continue;
                }
            }

            let tex_bg_key = if let Some(tex) = &mat.texture {
                let ptr = Arc::as_ptr(tex) as usize;
                if let Some(&bg_idx) = tex_ptr_map.get(&ptr) {
                    Some(bg_idx)
                } else {
                    let gtex = self.device.create_texture_with_data(
                        &self.queue,
                        &wgpu::TextureDescriptor {
                            label: Some("mat_base_tex"),
                            size: wgpu::Extent3d {
                                width: tex.width,
                                height: tex.height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format: wgpu::TextureFormat::Rgba8UnormSrgb,
                            usage: wgpu::TextureUsages::TEXTURE_BINDING,
                            view_formats: &[],
                            texture_binding_view_dimension: None,
                        },
                        wgpu::util::TextureDataOrder::LayerMajor,
                        &tex.rgba8,
                    );
                    let view = gtex.create_view(&Default::default());
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("mat_tex_bg"),
                        layout: &self.tex_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                            },
                        ],
                    });
                    let bg_idx = tex_bind_groups.len();
                    tex_bind_groups.push(bg);
                    tex_ptr_map.insert(ptr, bg_idx);
                    Some(bg_idx)
                }
            } else {
                None
            };

            let verts: Vec<VertexGpu> = (0..obj.local_mesh.positions.len())
                .map(|i| VertexGpu {
                    position: obj.local_mesh.positions[i],
                    normal: obj.local_mesh.normals[i],
                    uv: obj.local_mesh.uvs[i],
                })
                .collect();
            let indices: Vec<u32> = obj
                .local_mesh
                .indices
                .iter()
                .flat_map(|t| t.iter().copied())
                .collect();

            let vb = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh_vb"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            let ib = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh_ib"),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
            meshes.push(MeshBuffers {
                vb,
                ib,
                idx_count: indices.len() as u32,
                obj_idx: inst_idx,
                instance_count: 1,
                group_id: obj.instance_group_id.clone(),
                tex_bg_key,
            });
        }

        if gpu_objects.is_empty() {
            gpu_objects.push(ObjectDataGpu::zeroed());
        }
        let objects_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("objects_buf"),
                contents: bytemuck::cast_slice(&gpu_objects),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let (gpu_lights, _) = pack_gpu_lights(&scene.lights);
        let lights_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lights_buf"),
                contents: bytemuck::cast_slice(&gpu_lights),
                usage: wgpu::BufferUsages::STORAGE,
            });

        // Upload HDRI as Rgba16Float (filterable in WebGPU core!)
        let env_view = upload_env_texture(&self.device, &self.queue, env_map.as_deref());

        let shadow_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map"),
            size: wgpu::Extent3d {
                width: SHADOW_SIZE,
                height: SHADOW_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_view = shadow_tex.create_view(&Default::default());

        let globals_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals_bg"),
            layout: &self.globals_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: objects_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lights_buf.as_entire_binding(),
                },
            ],
        });

        let env_shadow_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("env_shadow_bg"),
            layout: &self.env_shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.shadow_sampler),
                },
            ],
        });

        let color_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr_color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_tex.create_view(&Default::default());

        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("main_depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("prismx_encoder"),
            });

        // Pass 1: Shadow pass
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if has_shadow > 0.5 {
                spass.set_pipeline(&self.shadow_pipeline);
                spass.set_bind_group(0, &globals_bg, &[]);
                for m in &meshes {
                    spass.set_vertex_buffer(0, m.vb.slice(..));
                    spass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                    spass.draw_indexed(0..m.idx_count, 0, m.obj_idx..(m.obj_idx + m.instance_count));
                }
            }
        }

        // Pass 2: Main HDR pass (optional skybox + PBR meshes)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pbr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if !matches!(scene.environment, EnvironmentSpec::Transparent) {
                pass.set_pipeline(&self.sky_pipeline);
                pass.set_bind_group(0, &globals_bg, &[]);
                pass.set_bind_group(1, &env_shadow_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            pass.set_pipeline(&self.main_pipeline);
            pass.set_bind_group(0, &globals_bg, &[]);
            pass.set_bind_group(1, &env_shadow_bg, &[]);
            for m in &meshes {
                let bg = match m.tex_bg_key {
                    Some(idx) => &tex_bind_groups[idx],
                    None => &self.fallback_tex_bg,
                };
                pass.set_bind_group(2, bg, &[]);
                pass.set_vertex_buffer(0, m.vb.slice(..));
                pass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.idx_count, 0, m.obj_idx..(m.obj_idx + m.instance_count));
            }
        }

        // Readback Rgba16Float aligned to 256 bytes per row
        let unpadded_bpr = width * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hdr_readback"),
            size: (padded_bpr as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderError::GpuError(format!("readback channel error: {e}")))?
            .map_err(|e| RenderError::GpuError(format!("readback map_async error: {e}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| RenderError::GpuError(format!("get_mapped_range error: {e}")))?;
        let mut rgba = Vec::with_capacity((width * height) as usize);
        for y in 0..height as usize {
            let row = &data[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
            for px in row.chunks_exact(8) {
                let r = f16::from_bits(u16::from_le_bytes([px[0], px[1]])).to_f32();
                let g = f16::from_bits(u16::from_le_bytes([px[2], px[3]])).to_f32();
                let b = f16::from_bits(u16::from_le_bytes([px[4], px[5]])).to_f32();
                let a = f16::from_bits(u16::from_le_bytes([px[6], px[7]])).to_f32();
                rgba.push([
                    if r.is_finite() { r.max(0.0) } else { 0.0 },
                    if g.is_finite() { g.max(0.0) } else { 0.0 },
                    if b.is_finite() { b.max(0.0) } else { 0.0 },
                    if a.is_finite() { a.clamp(0.0, 1.0) } else { 1.0 },
                ]);
            }
        }
        drop(data);
        readback_buf.unmap();

        Ok(HdrFrameBuffer {
            width,
            height,
            rgba,
            albedo: None,
            normal: None,
            depth: None,
            object_ids: None,
            shadow_catcher: None,
        })
    }
}

pub(crate) fn env_uniform_values(
    env: &EnvironmentSpec,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4], f32) {
    match env {
        EnvironmentSpec::Solid { color } => (
            [color[0], color[1], color[2], 0.0],
            [0.0; 4],
            [0.0; 4],
            [0.0, 0.0, 0.0, 1.0],
            0.0,
        ),
        EnvironmentSpec::Transparent => (
            [0.0, 0.0, 0.0, 1.0],
            [0.0; 4],
            [0.0; 4],
            [0.0, 0.0, 0.0, 1.0],
            0.0,
        ),
        EnvironmentSpec::Gradient {
            zenith,
            horizon,
            ground,
        } => (
            [0.0, 0.0, 0.0, 2.0],
            [zenith[0], zenith[1], zenith[2], 1.0],
            [horizon[0], horizon[1], horizon[2], 1.0],
            [ground[0], ground[1], ground[2], 1.0],
            0.0,
        ),
        EnvironmentSpec::Hdri {
            intensity,
            rotation_deg,
            ..
        } => (
            [0.0, 0.0, 0.0, 3.0],
            [0.0; 4],
            [0.0; 4],
            [0.0, 0.0, 0.0, *intensity],
            rotation_deg.to_radians(),
        ),
    }
}

pub(crate) fn pack_gpu_lights(lights: &[LightSpec]) -> (Vec<GpuLight>, u32) {
    let count = lights.len() as u32;
    let mut out: Vec<GpuLight> = lights
        .iter()
        .map(|l| match l {
            LightSpec::Directional {
                direction,
                color,
                intensity,
            } => GpuLight {
                pos_or_dir: [direction[0], direction[1], direction[2], 0.0],
                target_or_extra: [0.0; 4],
                color_intensity: [color[0], color[1], color[2], *intensity],
                cone_params: [0.0; 4],
            },
            LightSpec::Point {
                position,
                color,
                intensity,
            } => GpuLight {
                pos_or_dir: [position[0], position[1], position[2], 1.0],
                target_or_extra: [0.0; 4],
                color_intensity: [color[0], color[1], color[2], *intensity],
                cone_params: [0.0; 4],
            },
            LightSpec::Spot {
                position,
                target,
                color,
                intensity,
                inner_cone_deg,
                outer_cone_deg,
            } => GpuLight {
                pos_or_dir: [position[0], position[1], position[2], 2.0],
                target_or_extra: [target[0], target[1], target[2], 0.0],
                color_intensity: [color[0], color[1], color[2], *intensity],
                cone_params: [
                    inner_cone_deg.to_radians().cos(),
                    outer_cone_deg.to_radians().cos(),
                    0.0,
                    0.0,
                ],
            },
            LightSpec::Area {
                position,
                target,
                width,
                height,
                color,
                intensity,
            } => GpuLight {
                pos_or_dir: [position[0], position[1], position[2], 3.0],
                target_or_extra: [target[0], target[1], target[2], 0.0],
                color_intensity: [color[0], color[1], color[2], *intensity],
                cone_params: [0.0, 0.0, *width, *height],
            },
        })
        .collect();
    if out.is_empty() {
        out.push(GpuLight::zeroed());
    }
    (out, count)
}

pub(crate) fn upload_env_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    env_map: Option<&EnvMap>,
) -> wgpu::TextureView {
    if let Some(em) = env_map {
        let mut f16_bytes = Vec::with_capacity(em.pixels.len() * 8);
        for px in &em.pixels {
            f16_bytes.extend_from_slice(&f16::from_f32(px[0]).to_le_bytes());
            f16_bytes.extend_from_slice(&f16::from_f32(px[1]).to_le_bytes());
            f16_bytes.extend_from_slice(&f16::from_f32(px[2]).to_le_bytes());
            f16_bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        }
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("env_hdri"),
                size: wgpu::Extent3d {
                    width: em.width,
                    height: em.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &f16_bytes,
        );
        tex.create_view(&Default::default())
    } else {
        let zero = [0u8; 8];
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("env_dummy"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &zero,
        );
        tex.create_view(&Default::default())
    }
}
