from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import prismx


def _write_test_glb_box(path: Path, half: float = 0.5) -> None:
    pts = [
        (-half, -half, half),
        (half, -half, half),
        (half, half, half),
        (-half, half, half),
        (half, -half, -half),
        (-half, -half, -half),
        (-half, half, -half),
        (half, half, -half),
    ]
    idx = [
        0, 1, 2, 0, 2, 3,
        4, 5, 6, 4, 6, 7,
        1, 4, 7, 1, 7, 2,
        5, 0, 3, 5, 3, 6,
        3, 2, 7, 3, 7, 6,
        5, 4, 1, 5, 1, 0,
    ]
    bin_buf = bytearray()
    for x, y, z in pts:
        bin_buf.extend(struct.pack("<fff", x, y, z))
    idx_off = len(bin_buf)
    for i in idx:
        bin_buf.extend(struct.pack("<H", i))
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf_json = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "PyCube"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pts) * 12, "target": 34962},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx) * 2, "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pts),
                "type": "VEC3",
                "min": [-half, -half, -half],
                "max": [half, half, half],
            },
            {"bufferView": 1, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
        ],
    }
    jb = bytearray(json.dumps(gltf_json).encode("utf-8"))
    while len(jb) % 4 != 0:
        jb.extend(b" ")
    total = 12 + 8 + len(jb) + 8 + len(bin_buf)
    glb = bytearray()
    glb.extend(b"glTF")
    glb.extend(struct.pack("<III", 2, total, len(jb)))
    glb.extend(struct.pack("<I", 0x4E4F534A))
    glb.extend(jb)
    glb.extend(struct.pack("<II", len(bin_buf), 0x004E4942))
    glb.extend(bin_buf)
    path.write_bytes(bytes(glb))


class PrismxSdkTests(unittest.TestCase):
    def test_probe_and_validation_errors(self) -> None:
        info = prismx.probe()
        self.assertEqual(info["engine_version"], "0.1.0")
        self.assertGreaterEqual(info["cpu_cores"], 1)

        bad = prismx.Scene()
        bad.add_box("dup", material="missing_mat")
        bad.add_box("dup")
        with self.assertRaises(prismx.PrismxError) as ctx:
            bad.validate()
        self.assertEqual(ctx.exception.code, "VALIDATION_FAILED")
        codes = {d.code for d in ctx.exception.diagnostics}
        self.assertIn("DUPLICATE_OBJECT_ID", codes)
        self.assertIn("UNKNOWN_MATERIAL", codes)

    def test_explicit_gpu_pathtrace_uses_gpu_or_rejects_without_fallback(self) -> None:
        info = prismx.probe()
        scene = prismx.Scene(width=160, height=90)
        scene.add_directional_light(direction=[-0.4, -1.0, -0.3], intensity=3.0)
        scene.add_sphere("ball", radius=0.5, position=[0.0, 0.5, 0.0])
        with tempfile.TemporaryDirectory() as tmp:
            if info["gpu_available"]:
                res = scene.render_still(
                    Path(tmp) / "out.png",
                    engine="path_trace",
                    backend="gpu",
                    samples=4,
                    denoise=True,
                    denoise_iterations=2,
                )
                self.assertEqual(res["backend_used"], info["gpu_backend"])
                self.assertNotEqual(res["backend_used"], "cpu")
                self.assertTrue((Path(tmp) / "out.png").is_file())
            else:
                with self.assertRaises(prismx.PrismxError) as ctx:
                    scene.render_still(
                        Path(tmp) / "out.png",
                        engine="path_trace",
                        backend="gpu",
                        samples=2,
                    )
                self.assertEqual(ctx.exception.code, "GPU_UNAVAILABLE")

    def test_m1_lighting_telemetry_layered_pbr_and_denoiser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str, prismx.PrismxSession() as sess:
            tmp = Path(tmp_str)
            scene = prismx.Scene(width=320, height=180)
            scene.set_camera(position=[0.0, 1.3, 3.8], target=[0.0, 0.5, 0.0])
            scene.add_material(
                "velvet_marble",
                base_color=[0.85, 0.25, 0.18, 1.0],
                roughness=0.35,
                subsurface=0.35,
                subsurface_color=[0.95, 0.35, 0.25],
                sheen=0.45,
                sheen_tint=[1.0, 0.9, 0.85],
                procedural_texture={
                    "type": "noise",
                    "color_a": [0.75, 0.2, 0.15],
                    "color_b": [0.95, 0.45, 0.35],
                    "scale": 3.0,
                    "octaves": 4,
                },
            )
            scene.add_material(
                "checker_floor",
                roughness=0.6,
                procedural_texture={
                    "type": "checker",
                    "color_a": [0.12, 0.13, 0.15],
                    "color_b": [0.22, 0.24, 0.27],
                    "scale": 2.0,
                },
            )
            scene.add_plane("floor", width=10.0, depth=10.0, material="checker_floor", is_static_support=True)
            scene.add_sphere("hero", radius=0.5, material="velvet_marble", position=[0.0, 0.5, 0.0])

            # Negative 1: pitch dark environment, zero lights -> UNDEREXPOSED
            scene.set_environment_solid([0.001, 0.001, 0.001])
            dark = scene.inspect_lighting(samples=2, width=128, height=72, session=sess)
            dark_codes = {w["code"] for w in dark["warnings"]}
            self.assertIn("UNDEREXPOSED", dark_codes, dark["warnings"])

            # Negative 2: blown-out spotlight -> OVEREXPOSED
            scene.add_directional_light(direction=[0.0, -1.0, -0.3], intensity=120.0)
            blown = scene.inspect_lighting(samples=2, width=128, height=72, session=sess)
            blown_codes = {w["code"] for w in blown["warnings"]}
            self.assertIn("OVEREXPOSED", blown_codes, blown["warnings"])

            # Positive: agent resets lights -> studio backdrop + 3-point rig
            scene.lights.clear()
            scene.set_environment_solid([0.04, 0.05, 0.07])
            scene.add_three_point_lighting(target=[0.0, 0.5, 0.0], distance=4.0)
            healed = scene.inspect_lighting(samples=4, width=160, height=90, session=sess)
            healed_codes = {w["code"] for w in healed["warnings"]}
            self.assertNotIn("UNDEREXPOSED", healed_codes, healed["warnings"])
            self.assertNotIn("OVEREXPOSED", healed_codes, healed["warnings"])
            hero_lit = next(o for o in healed["objects"] if o["id"] == "hero")
            self.assertGreater(hero_lit["contrast_delta_e"], 10.0)

            # Test softbox helper + denoised path trace render
            scene.lights.clear()
            scene.add_studio_softbox_lighting(target=[0.0, 0.5, 0.0])
            out_png = tmp / "denoised_softbox.png"
            pt_res = scene.render_still(
                out_png,
                engine="path_trace",
                backend="auto",
                samples=4,
                max_bounces=4,
                denoise=True,
                denoise_iterations=3,
                session=sess,
            )
            self.assertGreater(out_png.stat().st_size, 1000)
            self.assertEqual(pt_res["engine_used"], "path_trace")

    def test_agent_zero_screenshot_self_healing_and_dual_track_render(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str, prismx.PrismxSession() as sess:
            tmp = Path(tmp_str)
            glb_path = tmp / "pedestal.glb"
            _write_test_glb_box(glb_path, 0.5)

            asset_info = prismx.inspect_asset(glb_path, session=sess)
            self.assertEqual(asset_info["format"], "glb")
            self.assertEqual(asset_info["triangle_count"], 12)
            self.assertAlmostEqual(asset_info["size_m"][1], 1.0, places=3)

            scene = prismx.Scene(width=320, height=180)
            scene.set_camera(position=[0.0, 1.5, 4.5], target=[0.0, 0.8, 0.0])
            scene.add_directional_light(direction=[-0.5, -1.0, -0.5], intensity=4.0)
            scene.add_material("gold", base_color=[0.95, 0.72, 0.25, 1.0], metallic=0.95, roughness=0.2)
            scene.add_plane("floor", width=12.0, depth=12.0, is_static_support=True)
            scene.add_gltf("pedestal", glb_path, position=[0.0, 0.5, 0.0])
            # Hero floats 25mm above pedestal + wall blocks hero + collides with pedestal
            scene.add_sphere("hero", radius=0.4, material="gold", position=[0.0, 1.425, 0.0])
            scene.add_box("blocker", size=[2.0, 2.0, 0.3], position=[0.0, 1.0, 1.8])

            spatial = scene.inspect_spatial(session=sess)
            warn_codes = {w["code"] for w in spatial["warnings"]}
            self.assertIn("FLOATING_OBJECT", warn_codes)
            hero_summary = next(o for o in spatial["objects"] if o["id"] == "hero")
            self.assertEqual(hero_summary["support_status"], "floating")
            self.assertAlmostEqual(hero_summary["vertical_gap_mm"] or 0.0, 25.0, delta=0.5)

            framing_blocked = scene.inspect_framing(session=sess)
            hero_frame = next(o for o in framing_blocked["objects"] if o["id"] == "hero")
            self.assertLess(hero_frame["visibility_pct"], 10.0)
            self.assertTrue(any(occ["id"] == "blocker" for occ in hero_frame["occluders"]))

            # Agent heals scene declaratively using spatial + framing telemetry without rendering
            scene.objects = [o for o in scene.objects if o["id"] != "blocker"]
            scene.place_on("hero", "pedestal", align_xz=True)

            t0 = time.perf_counter()
            healed_spatial = scene.inspect_spatial(session=sess)
            spatial_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(len(healed_spatial["warnings"]), 0, healed_spatial["warnings"])
            self.assertEqual(len(healed_spatial["collisions"]), 0)
            self.assertLess(spatial_ms, 500.0)

            healed_framing = scene.inspect_framing(session=sess)
            hero_ok = next(o for o in healed_framing["objects"] if o["id"] == "hero")
            self.assertGreater(hero_ok["visibility_pct"], 95.0)
            self.assertGreater(hero_ok["frame_coverage_pct"], 1.0)

            # Dual-track rendering: CPU PathTrace EXR + Raster PNG
            exr_path = tmp / "path_trace.exr"
            pt_res = scene.render_still(
                exr_path,
                engine="path_trace",
                backend="cpu",
                samples=4,
                max_bounces=4,
                seed=7,
                tone_mapper="agx",
                session=sess,
            )
            self.assertEqual(pt_res["backend_used"], "cpu")
            self.assertEqual(pt_res["format"], "exr")
            self.assertGreater(exr_path.stat().st_size, 1000)

            png_path = tmp / "raster.png"
            raster_res = scene.render_still(
                png_path,
                engine="raster",
                backend="auto",
                tone_mapper="agx",
                session=sess,
            )
            self.assertGreater(png_path.stat().st_size, 1000)
            probe_info = sess.probe()
            if probe_info["gpu_available"]:
                self.assertEqual(raster_res["backend_used"], probe_info["gpu_backend"])
            else:
                self.assertEqual(raster_res["backend_used"], "cpu")

    def test_m2_procedural_csg_physics_and_timeline(self) -> None:
        with prismx.PrismxSession() as sess, tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            scene = prismx.Scene(width=160, height=90)
            scene.set_camera(
                position=[0.0, 1.8, 7.2],
                target=[0.0, 0.5, 0.0],
                focal_length_mm=35.0,
                f_stop=2.0,
                focus_target_id="machined",
                shutter_angle_deg=180.0,
            )
            scene.set_timeline(fps=24.0, duration_s=1.0)
            scene.add_directional_light(direction=[-0.4, -1.0, -0.3], intensity=4.0)
            scene.add_plane("floor", width=20.0, depth=20.0, is_static_support=True)

            # Procedural modeling (extrude w/ hole, lathe, sweep), pure-Rust CSG, and instanced array
            scene.add_extrude(
                "plate",
                [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]],
                holes=[[[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]],
                depth=0.25,
                position=[-1.5, 0.5, 0.2],
            )
            scene.set_rigid_body("plate", body_type="static")
            scene.place_on("plate", "floor")

            scene.add_lathe(
                "vase",
                [[0.15, 0.0], [0.24, 0.25], [0.16, 0.55]],
                segments=16,
                position=[-1.5, 0.5, -1.1],
            )
            scene.set_rigid_body("vase", body_type="static")
            scene.place_on("vase", "floor")

            scene.add_sweep(
                "pipe",
                [[-0.07, -0.07], [0.07, -0.07], [0.07, 0.07], [-0.07, 0.07]],
                [[0.0, 0.0, 0.0], [0.0, 0.4, 0.0], [0.25, 0.7, 0.0]],
                position=[0.0, 0.5, -1.4],
            )
            scene.set_rigid_body("pipe", body_type="static")
            scene.place_on("pipe", "floor")

            scene.add_sphere("dots", radius=0.12, position=[-2.3, 0.12, 1.0])
            scene.set_rigid_body("dots", body_type="static")
            scene.set_array_pattern("dots", {"type": "linear", "count": 3, "offset": [0.0, 0.0, -0.45]})

            # Dynamic CSG machined block settled deterministically onto the floor
            scene.add_csg(
                "machined",
                "difference",
                {"type": "bevel_box", "size": [1.0, 0.8, 1.0], "bevel_radius": 0.06, "bevel_segments": 2},
                {"type": "cylinder", "radius_top": 0.25, "radius_bottom": 0.25, "height": 1.2, "segments": 16},
                position=[0.0, 1.2, 0.0],
            )

            settled = scene.settle(duration_s=2.0, apply=True, session=sess)
            self.assertTrue(settled["settled_all"])
            self.assertEqual(len(scene.inspect_spatial(session=sess)["collisions"]), 0)

            baked = scene.bake_physics(duration_s=0.5, fps=24.0, apply=False, session=sess)
            self.assertGreaterEqual(baked["frame_count"], 12)
            self.assertGreaterEqual(len(baked["tracks"]), 2)

            # Negative timeline check: animated mover collides through settled machined CSG part
            scene.add_box("mover", size=[0.8, 0.8, 0.8], position=[-2.0, 0.4, 0.0])
            scene.animate_object_position(
                "mover",
                [
                    (0.0, [-2.0, 0.4, 0.0]),
                    (0.5, [0.0, 0.4, 0.0]),
                    (1.0, [2.0, 0.4, 1.5]),
                ],
            )
            tl_bad = scene.inspect_timeline(start_frame=0, end_frame=24, session=sess)
            bad_codes = {iv["code"] for iv in tl_bad["intervals"]}
            self.assertIn("COLLISION_INTERVAL", bad_codes)

            # Positive timeline check: non-colliding, non-occluding path clears all timeline issues
            scene.animations = []
            scene.animate_object_position(
                "mover",
                [
                    (0.0, [1.6, 0.4, 0.0], "ease_in_out"),
                    (1.0, [2.4, 0.4, 0.0], "ease_in_out"),
                ],
            )
            tl_good = scene.inspect_timeline(start_frame=0, end_frame=24, session=sess)
            self.assertEqual(len(tl_good["intervals"]), 0, tl_good["intervals"])

            out_png = tmp / "m2_motion_blur.png"
            scene.render_still(
                out_png,
                engine="path_trace",
                backend="auto",
                samples=4,
                time_s=0.5,
                motion_blur_subframes=2,
                session=sess,
            )
            self.assertGreater(out_png.stat().st_size, 1000)

    def test_m3_aovs_video_export_manifest_and_preview(self) -> None:
        with prismx.PrismxSession() as sess, tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # Negative check: odd dimensions rejected cleanly for YUV420 MP4
            odd = prismx.Scene(width=161, height=90)
            odd.add_box("b")
            with self.assertRaises(prismx.PrismxError) as ctx_odd:
                odd.render_video(tmp / "odd.mp4", format="mp4", end_frame=1, session=sess)
            self.assertEqual(ctx_odd.exception.code, "VALIDATION_FAILED")
            self.assertIn("VIDEO_ODD_DIMENSIONS", {d.code for d in ctx_odd.exception.diagnostics})

            # Negative check: missing sidecar binary returns SIDECAR_UNAVAILABLE
            even = prismx.Scene(width=128, height=72)
            even.add_box("b")
            with self.assertRaises(prismx.PrismxError) as ctx_sc:
                even.render_video(
                    tmp / "missing_sidecar.webm",
                    format="sidecar_vp9_alpha",
                    end_frame=1,
                    ffmpeg_path="/nonexistent/prismx-missing-ffmpeg",
                    session=sess,
                )
            self.assertEqual(ctx_sc.exception.code, "SIDECAR_UNAVAILABLE")

            # Positive: ShadowCatcher + Transparent + 16-bit PNG + all 6 AOVs + framex_manifest.json
            scene = prismx.Scene(scene_id="m3_py", width=128, height=72)
            scene.set_environment_transparent()
            scene.set_camera(position=[0.0, 2.0, 4.0], target=[0.0, 0.4, 0.0])
            scene.set_timeline(fps=24.0, duration_s=0.25)
            scene.add_directional_light(direction=[-0.8, -0.7, 0.3], intensity=4.0)
            scene.add_plane("catcher", width=12.0, depth=12.0, is_static_support=True, is_shadow_catcher=True)
            scene.add_box("hero", size=[0.8, 0.8, 0.8], position=[0.0, 0.4, 0.0])
            scene.animate_object_rotation("hero", [(0.0, [0.0, 0.0, 0.0]), (0.25, [0.0, 60.0, 0.0])])

            still_path = tmp / "hero16.png"
            still_res = scene.render_still(
                still_path,
                engine="path_trace",
                backend="cpu",
                samples=2,
                output_format="png16",
                aovs=["beauty", "alpha", "shadow_catcher", "depth", "normal", "object_id"],
                write_manifest=True,
                session=sess,
            )
            self.assertEqual(still_res["format"], "png16")
            self.assertGreater(still_path.stat().st_size, 500)
            for key in ("beauty", "alpha", "shadow_catcher", "depth", "normal", "object_id"):
                self.assertIn(key, still_res["aovs"])
                self.assertTrue(Path(still_res["aovs"][key]).is_file())
            mf_path = Path(still_res["manifest_path"] or "")
            self.assertTrue(mf_path.is_file())
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            self.assertEqual(mf["alpha_mode"], "straight")
            self.assertGreaterEqual(len(mf["object_id_legend"]), 2)

            # Built-in Zero-GPL H.264 MP4 + EXR AOV sequence + WebM+Alpha
            mp4_path = tmp / "out.mp4"
            mp4_res = scene.render_video(
                mp4_path,
                format="mp4",
                engine="raster",
                backend="auto",
                start_frame=0,
                end_frame=3,
                aovs=["depth", "shadow_catcher"],
                aov_format="exr",
                write_manifest=True,
                session=sess,
            )
            self.assertEqual(mp4_res["frame_count"], 4)
            self.assertIn(b"ftyp", mp4_path.read_bytes())
            self.assertTrue(Path(mp4_res["manifest_path"] or "").is_file())

            webma_path = tmp / "alpha.webm"
            webma_res = scene.render_video(
                webma_path,
                format="webm_alpha",
                engine="raster",
                backend="cpu",
                start_frame=0,
                end_frame=3,
                session=sess,
            )
            self.assertEqual(webma_res["frame_count"], 4)
            self.assertEqual(webma_path.read_bytes()[:4], b"\x1a\x45\xdf\xa3")

            # Live read-only preview server
            with scene.preview(engine="raster", backend="cpu", session=sess) as pv:
                with urllib.request.urlopen(pv.url + "/", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("prismx Viewport", r.read().decode("utf-8"))
                with urllib.request.urlopen(pv.url + "/api/diagnostics?frame=0", timeout=5) as r:
                    diag = json.loads(r.read().decode("utf-8"))
                    self.assertIn("spatial", diag)
                req = urllib.request.Request(
                    pv.url + "/api/frame",
                    data=json.dumps({"frame": 0, "engine": "raster", "aov": "depth"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.read()[:4], b"\x89PNG")
                put_req = urllib.request.Request(pv.url + "/api/scene", data=b"{}", method="PUT")
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(put_req, timeout=5)
                self.assertEqual(http_err.exception.code, 405)


if __name__ == "__main__":
    unittest.main()
