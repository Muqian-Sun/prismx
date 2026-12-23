use prismx_ir::RenderBackend;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wgpu::{Backend, Backends, DeviceType, Instance, InstanceDescriptor};

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("geometry error: {0}")]
    Geom(#[from] prismx_geom::GeomError),
    #[error("GPU unavailable: {0}")]
    GpuUnavailable(String),
    #[error("GPU execution error: {0}")]
    GpuError(String),
    #[error("invalid render parameter: {0}")]
    InvalidParam(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub is_hardware: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostProbeReport {
    pub engine_version: String,
    pub protocol_version: u32,
    pub gpu_available: bool,
    pub gpu_backend: Option<String>,
    pub gpu_device: Option<String>,
    pub gpu_vendor_id: Option<u32>,
    pub software_adapter: Option<String>,
    pub adapters: Vec<AdapterSummary>,
    pub cpu_cores: usize,
    pub os: String,
    pub arch: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedBackend {
    Gpu,
    Cpu,
}

fn backend_name(b: Backend) -> &'static str {
    match b {
        Backend::Metal => "metal",
        Backend::Vulkan => "vulkan",
        Backend::Dx12 => "dx12",
        Backend::Gl => "gl",
        Backend::BrowserWebGpu => "webgpu",
        Backend::Noop => "noop",
    }
}

fn device_type_name(dt: DeviceType) -> &'static str {
    match dt {
        DeviceType::DiscreteGpu => "discrete_gpu",
        DeviceType::IntegratedGpu => "integrated_gpu",
        DeviceType::VirtualGpu => "virtual_gpu",
        DeviceType::Cpu => "cpu",
        DeviceType::Other => "other",
    }
}

fn is_hardware_device(dt: DeviceType, backend: Backend) -> bool {
    backend != Backend::Noop
        && matches!(dt, DeviceType::DiscreteGpu | DeviceType::IntegratedGpu | DeviceType::VirtualGpu)
}

pub fn probe_host() -> HostProbeReport {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::METAL | Backends::VULKAN | Backends::DX12,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(Backends::METAL | Backends::VULKAN | Backends::DX12));

    let mut summaries = Vec::with_capacity(adapters.len());
    let mut best_hw: Option<(u8, AdapterSummary)> = None;
    let mut software_adapter: Option<String> = None;

    for a in adapters {
        let info = a.get_info();
        let hw = is_hardware_device(info.device_type, info.backend);
        let summary = AdapterSummary {
            name: info.name.clone(),
            backend: backend_name(info.backend).to_string(),
            device_type: device_type_name(info.device_type).to_string(),
            vendor: info.vendor,
            device: info.device,
            is_hardware: hw,
        };
        if hw {
            let prio = match (info.device_type, info.backend) {
                (DeviceType::DiscreteGpu, Backend::Metal | Backend::Vulkan | Backend::Dx12) => 4,
                (DeviceType::IntegratedGpu, Backend::Metal | Backend::Vulkan | Backend::Dx12) => 3,
                _ => 2,
            };
            if best_hw.as_ref().is_none_or(|(p, _)| prio > *p) {
                best_hw = Some((prio, summary.clone()));
            }
        } else if info.device_type == DeviceType::Cpu && software_adapter.is_none() {
            software_adapter = Some(format!("{} ({})", info.name, backend_name(info.backend)));
        }
        summaries.push(summary);
    }

    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    HostProbeReport {
        engine_version: env!("CARGO_PKG_VERSION").to_string(),
        protocol_version: prismx_ir::PROTOCOL_VERSION,
        gpu_available: best_hw.is_some(),
        gpu_backend: best_hw.as_ref().map(|(_, s)| s.backend.clone()),
        gpu_device: best_hw.as_ref().map(|(_, s)| s.name.clone()),
        gpu_vendor_id: best_hw.as_ref().map(|(_, s)| s.vendor),
        software_adapter,
        adapters: summaries,
        cpu_cores,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
    }
}

/// Fail-closed hardware backend resolution: NEVER falls back from explicit `Gpu` to `Cpu`.
pub fn resolve_execution_backend(
    requested: RenderBackend,
    probe: &HostProbeReport,
) -> Result<ResolvedBackend, RenderError> {
    match requested {
        RenderBackend::Gpu => {
            if probe.gpu_available {
                Ok(ResolvedBackend::Gpu)
            } else {
                Err(RenderError::GpuUnavailable(format!(
                    "explicit backend='gpu' requested on {} ({}), but no hardware GPU adapter is available (software_adapter={:?})",
                    probe.os, probe.arch, probe.software_adapter
                )))
            }
        }
        RenderBackend::Cpu => Ok(ResolvedBackend::Cpu),
        RenderBackend::Auto => {
            if probe.gpu_available {
                Ok(ResolvedBackend::Gpu)
            } else {
                Ok(ResolvedBackend::Cpu)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_gpu_never_falls_back_to_cpu_when_no_gpu_present() {
        let no_gpu = HostProbeReport {
            engine_version: "0.1.0".into(),
            protocol_version: 1,
            gpu_available: false,
            gpu_backend: None,
            gpu_device: None,
            gpu_vendor_id: None,
            software_adapter: Some("llvmpipe (vulkan)".into()),
            adapters: vec![],
            cpu_cores: 8,
            os: "linux".into(),
            arch: "x86_64".into(),
        };
        let err = resolve_execution_backend(RenderBackend::Gpu, &no_gpu).unwrap_err();
        assert!(matches!(err, RenderError::GpuUnavailable(_)));
        assert_eq!(resolve_execution_backend(RenderBackend::Auto, &no_gpu).unwrap(), ResolvedBackend::Cpu);
        assert_eq!(resolve_execution_backend(RenderBackend::Cpu, &no_gpu).unwrap(), ResolvedBackend::Cpu);
    }
}
