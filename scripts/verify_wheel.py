#!/usr/bin/env python3
"""Fail-closed verification for built self-contained prismx Python wheels & npm tarballs.

Checks:
1. Wheel / tgz archive embeds the standalone platform-matching `prismx-runtime(.exe)` (> 1 MB).
2. Installing `.whl` into an isolated `--target` temp directory and running `python -I -S`
   with stripped env resolves the runtime inside that directory, runs `probe()`, `inspect_spatial()`,
   renders a 4-frame built-in zero-GPL H.264 MP4 + Depth AOV + `framex_manifest.json`,
   and confirms valid MP4 & PNG outputs.
3. `--verify-tgz`: installing `.tgz` via `npm install` into an isolated temp directory verifies
   `@prismx/sdk` resolves bundled `bin/prismx-runtime(.exe)`, completes `probe()`, and renders a
   4-frame built-in H.264 MP4.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

MIN_BINARY_BYTES = 1_000_000
STRIP_ENV_KEYS = (
    "_PRISMX_ENGINE_PATH",
    "PRISMX_RUNTIME_PATH",
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
)


def _expected_exe() -> str:
    return "prismx-runtime.exe" if sys.platform == "win32" else "prismx-runtime"


def _clean_smoke_env() -> dict[str, str]:
    strip = {k.upper() for k in STRIP_ENV_KEYS}
    return {k: v for k, v in os.environ.items() if k.upper() not in strip}


def _is_embedded_runtime_entry(name: str, exe: str) -> bool:
    return name == f"prismx/bin/{exe}" or name.endswith(f".data/purelib/prismx/bin/{exe}")


def verify_wheel_archive(artifacts_dir: Path) -> Path:
    whls = sorted(artifacts_dir.glob("*.whl"))
    if len(whls) != 1:
        raise SystemExit(f"Expected exactly 1 wheel in {artifacts_dir}, found: {whls}")
    whl = whls[0].resolve()
    exe = _expected_exe()

    with zipfile.ZipFile(whl) as zf:
        entries = [i for i in zf.infolist() if _is_embedded_runtime_entry(i.filename, exe)]
        if len(entries) != 1:
            raise SystemExit(
                f"Expected exactly 1 embedded {exe} in {whl.name}, found {len(entries)}; entries={zf.namelist()}"
            )
        entry = entries[0]
        if entry.file_size < MIN_BINARY_BYTES:
            raise SystemExit(
                f"Embedded runtime {entry.filename} in {whl.name} is too small: {entry.file_size} bytes"
            )
        print(f"Verified wheel archive: {whl.name} -> {entry.filename} ({entry.file_size} bytes)")
    return whl


def verify_wheel_install_smoke(whl: Path) -> None:
    exe = _expected_exe()
    with tempfile.TemporaryDirectory(prefix="prismx-wheel-smoke-") as tmp_str:
        tmp = Path(tmp_str).resolve()
        target_dir = tmp / "site"
        target_dir.mkdir(parents=True, exist_ok=True)
        if importlib.util.find_spec("pip") is not None:
            install_cmd = [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--target",
                str(target_dir),
                str(whl),
            ]
        elif (uv_bin := shutil.which("uv")) is not None:
            install_cmd = [
                uv_bin,
                "pip",
                "install",
                "--no-cache",
                "--python",
                sys.executable,
                "--target",
                str(target_dir),
                str(whl),
            ]
        else:
            raise SystemExit("Neither python -m pip nor uv was found to install wheel for smoke test")
        subprocess.run(install_cmd, check=True)

        # Isolated `python -I -S` ensures no editable install or external env fallback can mask packaging bugs.
        smoke_code = f"""
import json, pathlib, sys
sys.path.insert(0, {str(target_dir)!r})
import prismx
from prismx._runtime import _resolve_engine_binary

bin_path = _resolve_engine_binary()
assert bin_path.is_file(), f"missing binary: {{bin_path}}"
assert str(bin_path).startswith({str(target_dir)!r}), f"resolved binary outside wheel target dir: {{bin_path}}"
assert bin_path.name == {exe!r}, f"unexpected binary name: {{bin_path}}"

with prismx.PrismxSession() as sess:
    p = sess.probe()
    assert p["engine_version"] == "0.1.0", p
    s = prismx.Scene(width=128, height=72)
    s.set_environment_transparent()
    s.add_directional_light(direction=[-0.8, -0.7, 0.3], intensity=4.0)
    s.add_plane("catcher", width=10.0, depth=10.0, is_static_support=True, is_shadow_catcher=True)
    s.add_box("hero", size=[0.8, 0.8, 0.8], position=[0.0, 0.4, 0.0])
    s.set_timeline(fps=24.0, duration_s=0.2)
    s.animate_object_rotation("hero", [(0.0, [0.0, 0.0, 0.0]), (0.2, [0.0, 45.0, 0.0])])
    sp = s.inspect_spatial(session=sess)
    assert len(sp["collisions"]) == 0
    out_dir = pathlib.Path({str(tmp / "out")!r})
    out_dir.mkdir(parents=True, exist_ok=True)
    still = s.render_still(out_dir / "hero.png", engine="raster", backend="cpu", aovs=["depth", "shadow_catcher"], write_manifest=True, session=sess)
    assert pathlib.Path(still["aovs"]["depth"]).read_bytes()[:4] == b"\\x89PNG"
    mp4 = s.render_video(out_dir / "out.mp4", format="mp4", engine="raster", backend="cpu", start_frame=0, end_frame=3, session=sess)
    assert mp4["frame_count"] == 4
    assert b"ftyp" in (out_dir / "out.mp4").read_bytes()
print(json.dumps({{"wheel_smoke": "ok", "binary": str(bin_path), "backend": mp4["backend_used"]}}))
"""
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", smoke_code],
            env=_clean_smoke_env(),
            cwd=str(tmp),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        print(proc.stdout.strip())


def verify_tgz_archive_and_smoke(artifacts_dir: Path) -> None:
    tgzs = sorted(artifacts_dir.glob("*.tgz"))
    if len(tgzs) != 1:
        raise SystemExit(f"Expected exactly 1 .tgz tarball in {artifacts_dir}, found: {tgzs}")
    tgz = tgzs[0].resolve()
    exe = _expected_exe()

    with tarfile.open(tgz, "r:gz") as tf:
        members = {m.name: m for m in tf.getmembers()}
        target_member = f"package/bin/{exe}"
        if target_member not in members:
            raise SystemExit(f"Missing {target_member} in {tgz.name}; entries={sorted(members)[:25]}")
        if members[target_member].size < MIN_BINARY_BYTES:
            raise SystemExit(f"Embedded runtime in {tgz.name} is too small: {members[target_member].size}")
        print(f"Verified tarball archive: {tgz.name} -> {target_member} ({members[target_member].size} bytes)")

    npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
    npm_path = shutil.which(npm_cmd) or shutil.which("npm")
    node_path = shutil.which("node")
    if not npm_path or not node_path:
        raise SystemExit("npm and node must be available for --verify-tgz")

    with tempfile.TemporaryDirectory(prefix="prismx-tgz-smoke-") as tmp_str:
        tmp = Path(tmp_str).resolve()
        subprocess.run([npm_path, "init", "-y"], cwd=str(tmp), check=True, stdout=subprocess.DEVNULL)
        subprocess.run([npm_path, "install", "--no-audit", "--no-fund", str(tgz)], cwd=str(tmp), check=True)
        smoke_mjs = tmp / "smoke.mjs"
        smoke_mjs.write_text(
            f"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {{ PrismxSession, Scene, probe }} from '@prismx/sdk';

const p = await probe();
assert.equal(p.engine_version, '0.1.0');
const sess = new PrismxSession();
try {{
  const s = new Scene({{ width: 128, height: 72 }});
  s.addDirectionalLight({{ direction: [-0.8, -0.7, 0.3], intensity: 4.0 }});
  s.addPlane('floor', {{ width: 10.0, depth: 10.0, isStaticSupport: true }});
  s.addBox('box', {{ size: [0.8, 0.8, 0.8], position: [0.0, 0.4, 0.0] }});
  const outMp4 = path.join({json.dumps(str(tmp))}, 'ts_smoke.mp4');
  const res = await s.renderVideo(outMp4, {{
    format: 'mp4',
    engine: 'raster',
    backend: 'cpu',
    startFrame: 0,
    endFrame: 3,
    session: sess,
  }});
  assert.equal(res.frame_count, 4);
  assert.ok(fs.readFileSync(outMp4).includes(Buffer.from('ftyp')));
  console.log(JSON.stringify({{ tgz_smoke: 'ok', mp4_bytes: fs.statSync(outMp4).size }}));
}} finally {{
  await sess.close();
}}
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [node_path, str(smoke_mjs)],
            env=_clean_smoke_env(),
            cwd=str(tmp),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        print(proc.stdout.strip())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Verify built self-contained prismx Python wheel & npm tarball.")
    parser.add_argument("artifacts_dir", help="Directory containing built .whl and optional .tgz")
    parser.add_argument("--verify-tgz", action="store_true", help="Also verify the .tgz tarball via isolated npm install")
    args = parser.parse_args(argv)

    art = Path(args.artifacts_dir).resolve()
    whl = verify_wheel_archive(art)
    verify_wheel_install_smoke(whl)
    if args.verify_tgz:
        verify_tgz_archive_and_smoke(art)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
