# `prismx`

**AI-Native Data-Perceivable Cross-Platform 3D Engine (Rust + Python / TypeScript SDK)**

`prismx` replaces fragile headless GUI automation (`bpy.ops`, virtual framebuffers, silent GPU->CPU fallbacks, and pixel-guessing VLM screenshot loops) with a single-binary pure-Rust 3D core engineered specifically for AI Agents:

1. **Zero-Screenshot Structural Perception (`inspect_spatial` / `inspect_framing`)**:
   Instead of wasting tokens rendering images just to guess whether objects overlap, float, clip, or block the camera, `prismx` exposes exact metric ground truth in sub-millisecond structural queries:
   - `inspect_spatial()`: Exact millimeter collision penetration depth, resting/floating/sunken gaps, center-of-mass stability, semantic spatial graph, and actionable delta remediation.
   - `inspect_framing()`: Normalized camera frustum screen boxes, edge clipping, parallel BVH ray visibility percentages, and exact occluder lists.
2. **Declarative Spatial Constraints**: `place_on()`, `align_to()`, and `face_toward()` solve grounding and alignment deterministically before rendering.
3. **Dual-Track Rendering + Explicit Hardware Policy**:
   - Hardware GPU PBR Rasterizer (`wgpu` across macOS Metal, Linux Vulkan, Windows DX12/Vulkan) with directional shadow maps, Cook-Torrance GGX, HDRI IBL, and Troy Sobotka **AgX** tone mapping.
   - Pure-Rust multi-core CPU Monte Carlo Path Tracer (`rayon` + `obvhs` BVH2) with Next Event Estimation, glass refraction (`ior`/`transmission`), and linear HDR **OpenEXR** + **PNG** output.
   - `backend="gpu"` never silently falls back to CPU when no hardware GPU exists.
4. **Zero-GPL Commercial-Safe Dependency Chain**:
   - Audited with `deny.toml` and `scripts/audit_licenses.py` (0 GPL / AGPL / LGPL transitive dependencies).

## Quickstart (Python)

```python
import prismx

with prismx.PrismxSession() as sess:
    print(prismx.probe(session=sess))

    scene = prismx.Scene(width=1280, height=720)
    scene.add_material("gold", base_color=[0.95, 0.72, 0.25, 1.0], metallic=0.95, roughness=0.2)
    scene.add_plane("floor", width=10.0, depth=10.0, is_static_support=True)
    scene.add_sphere("hero", radius=0.5, material="gold", position=[0.0, 0.52, 0.0])
    scene.add_directional_light(direction=[-0.6, -1.0, -0.4], intensity=4.0)

    spatial = scene.inspect_spatial(session=sess)
    # Catch 20mm floating hero without rendering a single pixel, then fix declaratively:
    scene.place_on("hero", "floor")
    assert len(scene.inspect_spatial(session=sess)["warnings"]) == 0

    framing = scene.inspect_framing(session=sess)
    res = scene.render_still("out.png", engine="raster", backend="auto", session=sess)
```

## Development & Verification

```bash
python3 scripts/audit_licenses.py
cargo test --workspace
cargo build --release -p prismx-runtime
```
