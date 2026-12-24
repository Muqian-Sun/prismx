use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use prismx_encode::encode_png_bytes;
use prismx_geom::{build_world_bvh, resolve_scene_objects, SessionAssetCache};
use prismx_inspect::{inspect_framing, inspect_spatial};
use prismx_ir::{
    compute_effective_duration_s, evaluate_scene_at, AovPass, RenderBackend, RenderEngine,
    RenderStillOptions, SceneDocument, ToneMapper,
};
use prismx_physics::solve_scene_constraints;
use prismx_render::{
    encode_aov_rgba8, extract_aov_hdr, probe_host, render_scene_frame_with_aovs, GpuContext,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const VIEWER_HTML: &str = include_str!("viewer.html");

#[derive(Debug, Error)]
pub enum PreviewError {
    #[error("failed to bind preview HTTP server on {0}: {1}")]
    BindFailed(String, String),
}

#[derive(Debug, Clone, Deserialize)]
struct FrameRenderQuery {
    #[serde(default)]
    frame: Option<u32>,
    #[serde(default)]
    engine: Option<RenderEngine>,
    #[serde(default)]
    backend: Option<RenderBackend>,
    #[serde(default)]
    samples: Option<u32>,
    #[serde(default)]
    denoise: Option<bool>,
    #[serde(default)]
    aov: Option<AovPass>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    camera_position: Option<[f32; 3]>,
    #[serde(default)]
    camera_target: Option<[f32; 3]>,
}

#[derive(Serialize)]
struct SceneSummary<'a> {
    id: &'a str,
    width: u32,
    height: u32,
    fps: f32,
    duration_s: f32,
    total_frames: u32,
    camera: &'a prismx_ir::CameraSpec,
    default_engine: RenderEngine,
    default_backend: RenderBackend,
    object_ids: Vec<&'a str>,
    read_only: bool,
}

pub struct PreviewHandle {
    pub url: String,
    pub host: String,
    pub port: u16,
    server: Option<Arc<Server>>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl PreviewHandle {
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(srv) = &self.server {
            srv.unblock();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        drop(self.server.take());
    }
}

impl Drop for PreviewHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn header(name: &str, val: &str) -> Header {
    Header::from_bytes(name.as_bytes(), val.as_bytes()).expect("valid HTTP header")
}

fn json_response(status: u16, body: String) -> Response<Cursor<Vec<u8>>> {
    Response::from_data(body.into_bytes())
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", "application/json; charset=utf-8"))
        .with_header(header("Cache-Control", "no-store"))
}

fn text_response(status: u16, content_type: &str, body: &str) -> Response<Cursor<Vec<u8>>> {
    Response::from_data(body.as_bytes().to_vec())
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", content_type))
}

fn parse_query_map(url: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Some((_, q)) = url.split_once('?') else {
        return map;
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(k.to_string(), v.replace("%2C", ",").replace("%2c", ","));
    }
    map
}

fn parse_vec3_csv(s: &str) -> Option<[f32; 3]> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 3 {
        return None;
    }
    let x = parts[0].trim().parse::<f32>().ok()?;
    let y = parts[1].trim().parse::<f32>().ok()?;
    let z = parts[2].trim().parse::<f32>().ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

fn parse_aov_name(s: &str) -> AovPass {
    match s.trim() {
        "alpha" => AovPass::Alpha,
        "shadow_catcher" => AovPass::ShadowCatcher,
        "depth" => AovPass::Depth,
        "normal" => AovPass::Normal,
        "object_id" => AovPass::ObjectId,
        _ => AovPass::Beauty,
    }
}

fn handle_request(
    mut req: Request,
    base_scene: &SceneDocument,
    default_engine: RenderEngine,
    default_backend: RenderBackend,
    asset_cache: &mut SessionAssetCache,
    gpu_ctx: &mut Option<GpuContext>,
    probe_cache: &mut Option<prismx_render::HostProbeReport>,
) {
    let method = req.method().clone();
    let full_url = req.url().to_string();
    let path = full_url.split('?').next().unwrap_or("/");

    if !matches!(method, Method::Get | Method::Post) {
        let mut resp = text_response(405, "text/plain; charset=utf-8", "Method Not Allowed (read-only viewport)");
        resp.add_header(header("Allow", "GET, POST"));
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get && (path == "/" || path == "/index.html") {
        let _ = req.respond(text_response(200, "text/html; charset=utf-8", VIEWER_HTML));
        return;
    }

    if method == Method::Get && path == "/api/scene" {
        let fps = base_scene.timeline.fps.max(1.0);
        let dur = compute_effective_duration_s(base_scene);
        let total_frames = (dur * fps).round().max(0.0) as u32;
        let summary = SceneSummary {
            id: &base_scene.id,
            width: base_scene.width,
            height: base_scene.height,
            fps,
            duration_s: dur,
            total_frames,
            camera: &base_scene.camera,
            default_engine,
            default_backend,
            object_ids: base_scene.objects.iter().map(|o| o.id.as_str()).collect(),
            read_only: true,
        };
        let body = serde_json::to_string(&summary).unwrap_or_else(|_| "{}".into());
        let _ = req.respond(json_response(200, body));
        return;
    }

    if method == Method::Get && path == "/api/diagnostics" {
        let q = parse_query_map(&full_url);
        let frame = q.get("frame").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let fps = base_scene.timeline.fps.max(1.0);
        let mut eval_scene = evaluate_scene_at(base_scene, frame as f32 / fps);
        if let Some(pos) = q.get("cam_pos").and_then(|v| parse_vec3_csv(v)) {
            eval_scene.camera.position = pos;
        }
        if let Some(tgt) = q.get("cam_target").and_then(|v| parse_vec3_csv(v)) {
            eval_scene.camera.target = tgt;
        }
        let mut objects = match resolve_scene_objects(&eval_scene, Some(asset_cache)) {
            Ok(o) => o,
            Err(e) => {
                let _ = req.respond(json_response(400, serde_json::json!({ "error": e.to_string() }).to_string()));
                return;
            }
        };
        if let Err(e) = solve_scene_constraints(&eval_scene, &mut objects) {
            let _ = req.respond(json_response(400, serde_json::json!({ "error": e.to_string() }).to_string()));
            return;
        }
        let spatial = inspect_spatial(&eval_scene, &objects);
        let bvh = build_world_bvh(&objects, &BTreeMap::new());
        let framing = inspect_framing(&eval_scene, &objects, &bvh, 96, 54);
        let aspect = eval_scene.width as f32 / eval_scene.height.max(1) as f32;
        let vp = (eval_scene.camera.projection_matrix(aspect) * eval_scene.camera.view_matrix())
            .to_cols_array_2d();
        let body = serde_json::json!({
            "frame": frame,
            "camera": eval_scene.camera,
            "view_proj": vp,
            "spatial": spatial,
            "framing": framing,
        });
        let _ = req.respond(json_response(200, body.to_string()));
        return;
    }

    if path == "/api/frame" {
        let mut params = FrameRenderQuery {
            frame: None,
            engine: None,
            backend: None,
            samples: None,
            denoise: None,
            aov: None,
            width: None,
            height: None,
            camera_position: None,
            camera_target: None,
        };
        if method == Method::Post {
            let mut body_str = String::new();
            let _ = req.as_reader().read_to_string(&mut body_str);
            if !body_str.trim().is_empty() {
                match serde_json::from_str::<FrameRenderQuery>(&body_str) {
                    Ok(parsed) => params = parsed,
                    Err(e) => {
                        let _ = req.respond(json_response(400, serde_json::json!({ "error": e.to_string() }).to_string()));
                        return;
                    }
                }
            }
        } else {
            let q = parse_query_map(&full_url);
            params.frame = q.get("frame").and_then(|v| v.parse::<u32>().ok());
            params.engine = q.get("engine").map(|v| if v == "path_trace" { RenderEngine::PathTrace } else { RenderEngine::Raster });
            params.samples = q.get("samples").and_then(|v| v.parse::<u32>().ok());
            params.denoise = q.get("denoise").map(|v| v == "true" || v == "1");
            params.aov = q.get("aov").map(|v| parse_aov_name(v));
            params.width = q.get("width").and_then(|v| v.parse::<u32>().ok());
            params.height = q.get("height").and_then(|v| v.parse::<u32>().ok());
            params.camera_position = q.get("cam_pos").and_then(|v| parse_vec3_csv(v));
            params.camera_target = q.get("cam_target").and_then(|v| parse_vec3_csv(v));
        }

        let mut render_scene = base_scene.clone();
        if let Some(w) = params.width {
            render_scene.width = w.clamp(32, 1920);
        } else if render_scene.width > 1280 {
            let scale = 1280.0 / render_scene.width as f32;
            render_scene.width = 1280;
            render_scene.height = ((render_scene.height as f32) * scale).round().max(32.0) as u32;
        }
        if let Some(h) = params.height {
            render_scene.height = h.clamp(32, 1080);
        }
        let fps = render_scene.timeline.fps.max(1.0);
        let frame = params.frame.unwrap_or(0);
        let aov = params.aov.unwrap_or(AovPass::Beauty);
        if params.camera_position.is_some() || params.camera_target.is_some() {
            let eval = evaluate_scene_at(&render_scene, frame as f32 / fps);
            render_scene = eval;
            if let Some(p) = params.camera_position {
                render_scene.camera.position = p;
            }
            if let Some(t) = params.camera_target {
                render_scene.camera.target = t;
            }
            render_scene.animations.clear();
        }
        if probe_cache.is_none() {
            *probe_cache = Some(probe_host());
        }
        let opts = RenderStillOptions {
            engine: params.engine.unwrap_or(default_engine),
            backend: params.backend.unwrap_or(default_backend),
            samples: params.samples.unwrap_or(4).clamp(1, 32),
            max_bounces: 4,
            seed: frame as u64,
            indirect_clamp: 10.0,
            denoise: params.denoise.unwrap_or(false),
            denoise_iterations: 2,
            tone_mapper: ToneMapper::AgX,
            time_s: None,
            frame: if render_scene.animations.is_empty() { None } else { Some(frame) },
            aovs: if matches!(aov, AovPass::Beauty) { Vec::new() } else { vec![aov] },
            ..Default::default()
        };

        match render_scene_frame_with_aovs(
            &render_scene,
            &opts,
            Some(asset_cache),
            Some(gpu_ctx),
            probe_cache.as_ref(),
        ) {
            Ok(res) => {
                let near = res.evaluated_scene.camera.near;
                let max_d = res.evaluated_scene.camera.far.min(100.0).max(near + 1.0);
                let hdr_pass = extract_aov_hdr(&res.frame.hdr, aov, &res.objects, near, max_d, false);
                let rgba8 = encode_aov_rgba8(aov, &hdr_pass, opts.tone_mapper);
                match encode_png_bytes(res.frame.hdr.width, res.frame.hdr.height, rgba8) {
                    Ok(png) => {
                        let resp = Response::from_data(png)
                            .with_status_code(StatusCode(200))
                            .with_header(header("Content-Type", "image/png"))
                            .with_header(header("X-Prismx-Backend", &res.frame.backend_used))
                            .with_header(header("X-Prismx-Elapsed-Ms", &format!("{:.2}", res.frame.elapsed_ms)));
                        let _ = req.respond(resp);
                    }
                    Err(e) => {
                        let _ = req.respond(json_response(500, serde_json::json!({ "error": e.to_string() }).to_string()));
                    }
                }
            }
            Err(e) => {
                let _ = req.respond(json_response(400, serde_json::json!({ "error": e.to_string() }).to_string()));
            }
        }
        return;
    }

    let status = if matches!(method, Method::Post) { 405 } else { 404 };
    let msg = if status == 405 { "Method Not Allowed (read-only viewport)" } else { "Not Found" };
    let _ = req.respond(text_response(status, "text/plain; charset=utf-8", msg));
}

pub fn start_preview_server(
    scene: SceneDocument,
    host: impl AsRef<str>,
    port: u16,
    default_engine: RenderEngine,
    default_backend: RenderBackend,
) -> Result<PreviewHandle, PreviewError> {
    let host_str = host.as_ref().trim().to_string();
    let bind_addr = format!("{host_str}:{port}");
    let server = Server::http(&bind_addr)
        .map_err(|e| PreviewError::BindFailed(bind_addr.clone(), e.to_string()))?;
    let actual_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);
    let url = format!("http://{host_str}:{actual_port}");
    let server = Arc::new(server);
    let stop_flag = Arc::new(AtomicBool::new(false));

    let srv_clone = Arc::clone(&server);
    let stop_clone = Arc::clone(&stop_flag);

    let worker = thread::spawn(move || {
        let mut asset_cache = SessionAssetCache::default();
        let mut gpu_ctx: Option<GpuContext> = None;
        let mut probe_cache = None;

        while !stop_clone.load(Ordering::Relaxed) {
            match srv_clone.recv_timeout(Duration::from_millis(80)) {
                Ok(Some(req)) => {
                    handle_request(
                        req,
                        &scene,
                        default_engine,
                        default_backend,
                        &mut asset_cache,
                        &mut gpu_ctx,
                        &mut probe_cache,
                    );
                }
                Ok(None) => continue,
                Err(_) => break,
            }
        }
    });

    Ok(PreviewHandle {
        url,
        host: host_str,
        port: actual_port,
        server: Some(server),
        stop_flag,
        worker: Some(worker),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use prismx_ir::{GeometrySpec, LightSpec, SceneObject, TransformSpec};
    use std::io::{Read, Write};
    use std::net::TcpStream;

    fn http_exchange(host: &str, port: u16, raw_req: &str) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect((host, port)).unwrap();
        stream.write_all(raw_req.as_bytes()).unwrap();
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let split_pos = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let head = String::from_utf8_lossy(&resp[..split_pos]).to_string();
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let body = resp[split_pos + 4..].to_vec();
        (status, head, body)
    }

    #[test]
    fn preview_server_serves_viewport_diagnostics_frames_and_rejects_mutations() {
        let mut scene = SceneDocument {
            id: "preview_test".into(),
            width: 160,
            height: 90,
            ..Default::default()
        };
        scene.lights.push(LightSpec::Directional {
            direction: [-0.4, -1.0, -0.3],
            color: [1.0, 1.0, 1.0],
            intensity: 3.5,
        });
        scene.objects.push(SceneObject {
            id: "a".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            transform: TransformSpec {
                position: [0.0, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        // Intentionally overlapping box to prove live diagnostics surface collision
        scene.objects.push(SceneObject {
            id: "b".into(),
            geometry: GeometrySpec::Box {
                size: [1.0, 1.0, 1.0],
            },
            transform: TransformSpec {
                position: [0.5, 0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });

        let mut handle = start_preview_server(
            scene,
            "127.0.0.1",
            0,
            RenderEngine::Raster,
            RenderBackend::Auto,
        )
        .unwrap();
        assert!(handle.port > 0);
        assert!(handle.url.starts_with("http://127.0.0.1:"));

        let (st_html, _, body_html) = http_exchange(
            "127.0.0.1",
            handle.port,
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st_html, 200);
        assert!(String::from_utf8_lossy(&body_html).contains("prismx Viewport"));

        let (st_scene, _, body_scene) = http_exchange(
            "127.0.0.1",
            handle.port,
            "GET /api/scene HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st_scene, 200);
        let scene_json: serde_json::Value = serde_json::from_slice(&body_scene).unwrap();
        assert_eq!(scene_json["id"], "preview_test");
        assert_eq!(scene_json["read_only"], true);

        let (st_diag, _, body_diag) = http_exchange(
            "127.0.0.1",
            handle.port,
            "GET /api/diagnostics?frame=0 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(st_diag, 200);
        let diag_json: serde_json::Value = serde_json::from_slice(&body_diag).unwrap();
        assert!(!diag_json["spatial"]["collisions"].as_array().unwrap().is_empty());

        for payload in [
            r#"{"frame":0,"engine":"raster","samples":1,"aov":"beauty"}"#,
            r#"{"frame":0,"engine":"path_trace","backend":"cpu","samples":2,"aov":"depth"}"#,
        ] {
            let req = format!(
                "POST /api/frame HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                payload.len(),
                payload
            );
            let (st_f, _, body_f) = http_exchange("127.0.0.1", handle.port, &req);
            assert_eq!(st_f, 200);
            assert_eq!(&body_f[..4], b"\x89PNG");
        }

        // Negative check: read-only server rejects PUT/DELETE mutations
        let (st_put, _, _) = http_exchange(
            "127.0.0.1",
            handle.port,
            "PUT /api/scene HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        assert_eq!(st_put, 405);

        handle.stop();
        assert!(TcpStream::connect(("127.0.0.1", handle.port)).is_err());
    }
}
