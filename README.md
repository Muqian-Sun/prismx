# `prismx`

**AI-Native Data-Perceivable Cross-Platform 3D Engine (Rust + Python / TypeScript SDK)**

`prismx` replaces fragile headless GUI automation (`bpy.ops`, virtual framebuffers, silent GPU->CPU fallbacks, and pixel-guessing VLM screenshot loops) with a single-binary pure-Rust 3D core engineered specifically for AI Agents:

1. **4-Layer Zero-Screenshot Structural Perception (`inspect_*`)**:
   Instead of wasting tokens rendering images just to guess whether objects overlap, float, clip, look dark, or collide over time, `prismx` exposes exact metric ground truth:
   - `inspect_spatial()`: Exact millimeter collision penetration depth, resting/floating/sunken gaps, center-of-mass stability, semantic spatial graph, and actionable delta remediation.
   - `inspect_framing()`: Normalized camera frustum screen boxes, edge clipping, parallel BVH ray visibility percentages, and exact occluder lists.
   - `inspect_lighting()`: Linear-luminance & EV exposure distribution, key-to-fill ratios, crushed shadows / clipped highlights, and background contrast ($\Delta E$).
   - `inspect_timeline()`: Parallel temporal scan across frames reporting collision, floating, out-of-frame, edge-clipping, occlusion spike, and camera jerk intervals.
2. **Procedural Modeling, Pure-Rust CSG & Animation**:
   - Native procedural builders (`Extrude` w/ holes & bevels, `Lathe`, `Sweep`, `BevelBox`, `Text3D` via `ttf-parser` + `fontdb`), pure-Rust `manifold-rust` CSG booleans (`union` / `difference` / `intersection`), glTF skeletal skinning & morph targets, and hardware-instanced `Linear` / `Grid` / `Radial` array patterns.
   - Declarative constraints (`place_on`, `align_to`, `face_toward`), keyframed curves (`linear`, `ease_*`, `step`, `cubic_bezier`), `camera_orbit`, Centripetal Catmull-Rom `camera_spline`, and deterministic `rapier3d` rigid-body `settle()` & `bake_physics()`.
3. **Dual-Track Rendering, Physical Camera & Multi-Pass AOV Export**:
   - Hardware GPU PBR Rasterizer (`wgpu` across macOS Metal, Linux Vulkan, Windows DX12/Vulkan) with instanced draw calls, directional shadow maps, layered PBR (clearcoat, subsurface, sheen, procedural textures), HDRI IBL, and Troy Sobotka **AgX** / ACES tone mapping.
   - CPU (`rayon` + `obvhs` BVH2) and GPU compute Monte Carlo Path Tracer with Next Event Estimation, glass refraction (`ior`/`transmission`), À-Trous SVGF denoiser, physical lens thin-lens DoF (`focal_length_mm`, `f_stop`, `focus_target_id`), shutter motion blur, and **zero-node AOV passes** (`beauty`, `alpha`, `shadow_catcher`, `depth`, `normal`, `object_id`) + `framex_manifest.json` handoff.
   - Built-in Zero-GPL video/image exporters (**H.264 MP4** via `openh264` + `muxide`, **VP8 WebM / WebM+Alpha** via `vp8-encoder`, **8/16-bit PNG** & **linear HDR OpenEXR** sequences, plus optional external FFmpeg sidecar pipelines) and local read-only interactive `preview()` viewport.
   - `backend="gpu"` never silently falls back to CPU when no hardware GPU exists.
4. **Zero-GPL Commercial-Safe Dependency Chain**:
   - Audited with `deny.toml` and `scripts/audit_licenses.py` (0 GPL / AGPL / LGPL transitive dependencies), distributed as self-contained Python wheels and npm packages bundling `prismx-runtime`.

## Quickstart (Python)

```python
import prismx

with prismx.PrismxSession() as sess:
    print(prismx.probe(session=sess))

    scene = prismx.Scene(width=1280, height=720)
    scene.set_camera(position=[0.0, 1.8, 6.0], target=[0.0, 0.5, 0.0], focal_length_mm=35.0, f_stop=2.8)
    scene.add_material("gold", base_color=[0.95, 0.72, 0.25, 1.0], metallic=0.95, roughness=0.2)
    scene.add_plane("floor", width=12.0, depth=12.0, is_static_support=True)
    scene.add_csg(
        "machined",
        "difference",
        {"type": "bevel_box", "size": [1.0, 0.8, 1.0], "bevel_radius": 0.06, "bevel_segments": 2},
        {"type": "cylinder", "radius_top": 0.25, "radius_bottom": 0.25, "height": 1.2, "segments": 16},
        material="gold",
        position=[0.0, 1.2, 0.0],
    )
    scene.add_three_point_lighting(target=[0.0, 0.5, 0.0])

    # Settle physics deterministically and verify 0 collisions + clean framing before rendering
    scene.settle(apply=True, session=sess)
    assert len(scene.inspect_spatial(session=sess)["warnings"]) == 0

    framing = scene.inspect_framing(session=sess)
    res = scene.render_still("out.png", engine="path_trace", backend="auto", denoise=True, session=sess)
```

## Development & Verification

```bash
python3 scripts/audit_licenses.py
cargo test --workspace
cargo build --release -p prismx-runtime
```
