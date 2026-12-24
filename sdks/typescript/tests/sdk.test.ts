import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PrismxError, PrismxSession, Scene, probe } from '../src/index.js';

test('probe reports host capabilities and engine version', async () => {
  const report = await probe();
  assert.equal(report.engine_version, '0.1.0');
  assert.ok(report.cpu_cores >= 1);
});

test('validate surfaces structured diagnostics on duplicate ID and unknown material', async () => {
  const bad = new Scene();
  bad.addBox('dup', { material: 'nope' });
  bad.addBox('dup');
  await assert.rejects(
    () => bad.validate(),
    (err: unknown) => {
      assert.ok(err instanceof PrismxError);
      assert.equal(err.code, 'VALIDATION_FAILED');
      const codes = new Set(err.diagnostics.map((d) => d.code));
      assert.ok(codes.has('DUPLICATE_OBJECT_ID'));
      assert.ok(codes.has('UNKNOWN_MATERIAL'));
      return true;
    },
  );
});

test('warm PrismxSession runs spatial -> placeOn -> framing -> renderStill cleanly', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'prismx-ts-test-'));
  const session = new PrismxSession();
  try {
    const scene = new Scene({ width: 320, height: 180 });
    scene.setCamera({ position: [0.0, 1.5, 4.5], target: [0.0, 0.5, 0.0] });
    scene.addDirectionalLight({ direction: [-0.5, -1.0, -0.4], intensity: 4.0 });
    scene.addMaterial('cobalt', { baseColor: [0.15, 0.45, 0.9, 1.0], metallic: 0.7, roughness: 0.25 });
    scene.addPlane('floor', { width: 10.0, depth: 10.0, isStaticSupport: true });
    // Intentionally float by 30mm
    scene.addBox('cube', { size: [1.0, 1.0, 1.0], material: 'cobalt', position: [0.0, 0.53, 0.0] });

    const sp1 = await scene.inspectSpatial({ session });
    assert.ok(sp1.warnings.some((w) => w.code === 'FLOATING_OBJECT'));

    scene.placeOn('cube', 'floor');
    const t0 = performance.now();
    const sp2 = await scene.inspectSpatial({ session });
    const dtMs = performance.now() - t0;
    assert.equal(sp2.warnings.length, 0);
    assert.ok(dtMs < 500.0, `warm inspectSpatial took ${dtMs}ms`);

    const fr = await scene.inspectFraming({ session });
    const cubeFrame = fr.objects.find((o) => o.id === 'cube');
    assert.ok(cubeFrame && cubeFrame.visibility_pct > 95.0);

    const outPng = path.join(tmpDir, 'render.png');
    const res = await scene.renderStill(outPng, { engine: 'raster', backend: 'auto', session });
    assert.ok(fs.statSync(outPng).size > 1000);
    assert.equal(res.width, 320);

    // M1 telemetry + layered PBR + procedural texture + 3-point rig + denoised path_trace
    scene.addMaterial('velvet', {
      baseColor: [0.85, 0.25, 0.18, 1.0],
      roughness: 0.35,
      subsurface: 0.35,
      subsurfaceColor: [0.95, 0.35, 0.25],
      sheen: 0.45,
      sheenTint: [1.0, 0.9, 0.85],
      proceduralTexture: { type: 'checker', color_a: [0.7, 0.2, 0.15], color_b: [0.95, 0.4, 0.3], scale: 3.0 },
    });
    scene.objects[1].material = 'velvet';
    scene.lights = [];
    scene.setEnvironmentSolid([0.001, 0.001, 0.001]);
    const darkReport = await scene.inspectLighting({ samples: 2, width: 128, height: 72, session });
    assert.ok(darkReport.warnings.some((w) => w.code === 'UNDEREXPOSED'));

    scene.setEnvironmentSolid([0.04, 0.05, 0.07]);
    scene.addThreePointLighting({ target: [0.0, 0.5, 0.0], distance: 4.0 });
    const healedReport = await scene.inspectLighting({ samples: 4, width: 160, height: 90, session });
    assert.ok(!healedReport.warnings.some((w) => w.code === 'UNDEREXPOSED' || w.code === 'OVEREXPOSED'));
    const cubeLit = healedReport.objects.find((o) => o.id === 'cube');
    assert.ok(cubeLit && cubeLit.contrast_delta_e > 10.0);

    const ptPng = path.join(tmpDir, 'pathtrace_denoised.png');
    const ptRes = await scene.renderStill(ptPng, {
      engine: 'path_trace',
      backend: 'auto',
      samples: 4,
      maxBounces: 4,
      denoise: true,
      denoiseIterations: 3,
      session,
    });
    assert.equal(ptRes.engine_used, 'path_trace');
    assert.ok(fs.statSync(ptPng).size > 1000);

    // M2 modeling, rigid-body settle, physical camera, and Layer-4 timeline inspection
    const m2 = new Scene({ width: 160, height: 90 });
    m2.setCamera({
      position: [0.0, 1.5, 6.0],
      target: [0.0, 0.5, 0.0],
      focalLengthMm: 35.0,
      fStop: 2.0,
      focusTargetId: 'machined',
      shutterAngleDeg: 180.0,
    });
    m2.setTimeline({ fps: 24.0, durationS: 1.0 });
    m2.addDirectionalLight({ direction: [-0.4, -1.0, -0.3], intensity: 4.0 });
    m2.addPlane('floor', { width: 20.0, depth: 20.0, isStaticSupport: true });
    m2.addCsg(
      'machined',
      'difference',
      { type: 'bevel_box', size: [1.0, 0.8, 1.0], bevel_radius: 0.06, bevel_segments: 2 },
      { type: 'cylinder', radius_top: 0.25, radius_bottom: 0.25, height: 1.2, segments: 16 },
      { position: [0.0, 1.2, 0.0] },
    );
    const settled = await m2.settle({ durationS: 2.0, apply: true, session });
    assert.ok(settled.settled_all);
    const spAfter = await m2.inspectSpatial({ session });
    assert.equal(spAfter.collisions.length, 0);

    m2.addBox('mover', { size: [0.8, 0.8, 0.8], position: [-2.0, 0.4, 0.0] });
    m2.animateObjectPosition('mover', [
      { timeS: 0.0, value: [-2.0, 0.4, 0.0] },
      { timeS: 0.5, value: [0.0, 0.4, 0.0] },
      { timeS: 1.0, value: [2.0, 0.4, 1.5] },
    ]);
    const tlBad = await m2.inspectTimeline({ startFrame: 0, endFrame: 24, session });
    assert.ok(tlBad.intervals.some((iv) => iv.code === 'COLLISION_INTERVAL'));

    m2.animations = [];
    m2.animateObjectPosition('mover', [
      { timeS: 0.0, value: [1.4, 0.4, 0.0], easing: 'ease_in_out' },
      { timeS: 1.0, value: [2.2, 0.4, 0.0], easing: 'ease_in_out' },
    ]);
    const tlGood = await m2.inspectTimeline({ startFrame: 0, endFrame: 24, session });
    assert.equal(tlGood.intervals.length, 0);

    const mbPng = path.join(tmpDir, 'm2_motion_blur.png');
    await m2.renderStill(mbPng, {
      engine: 'path_trace',
      backend: 'auto',
      samples: 4,
      timeS: 0.5,
      motionBlurSubframes: 2,
      session,
    });
    assert.ok(fs.statSync(mbPng).size > 1000);

    // M3: Negative odd-dimension video & missing sidecar, plus AOVs + 16-bit PNG + MP4/WebM+Alpha + Preview
    const oddScene = new Scene({ width: 161, height: 90 });
    oddScene.addBox('b');
    await assert.rejects(
      () => oddScene.renderVideo(path.join(tmpDir, 'odd.mp4'), { format: 'mp4', endFrame: 1, session }),
      (err: unknown) => {
        assert.ok(err instanceof PrismxError);
        assert.equal(err.code, 'VALIDATION_FAILED');
        assert.ok(err.diagnostics.some((d) => d.code === 'VIDEO_ODD_DIMENSIONS'));
        return true;
      },
    );

    const evenScene = new Scene({ width: 128, height: 72 });
    evenScene.addBox('b');
    await assert.rejects(
      () =>
        evenScene.renderVideo(path.join(tmpDir, 'missing_sc.webm'), {
          format: 'sidecar_vp9_alpha',
          endFrame: 1,
          ffmpegPath: '/nonexistent/prismx-missing-ffmpeg',
          session,
        }),
      (err: unknown) => err instanceof PrismxError && err.code === 'SIDECAR_UNAVAILABLE',
    );

    const m3 = new Scene({ id: 'm3_ts', width: 128, height: 72 });
    m3.setEnvironmentTransparent();
    m3.setCamera({ position: [0.0, 2.0, 4.0], target: [0.0, 0.4, 0.0] });
    m3.setTimeline({ fps: 24.0, durationS: 0.25 });
    m3.addDirectionalLight({ direction: [-0.8, -0.7, 0.3], intensity: 4.0 });
    m3.addPlane('catcher', { width: 12.0, depth: 12.0, isStaticSupport: true, isShadowCatcher: true });
    m3.addBox('hero', { size: [0.8, 0.8, 0.8], position: [0.0, 0.4, 0.0] });

    const still16 = path.join(tmpDir, 'm3_16.png');
    const stillRes = await m3.renderStill(still16, {
      engine: 'path_trace',
      backend: 'cpu',
      samples: 2,
      format: 'png16',
      aovs: ['beauty', 'alpha', 'shadow_catcher', 'depth', 'normal', 'object_id'],
      writeManifest: true,
      session,
    });
    assert.equal(stillRes.format, 'png16');
    assert.ok(stillRes.manifest_path && fs.existsSync(stillRes.manifest_path));
    assert.ok(fs.existsSync(stillRes.aovs.shadow_catcher));
    assert.ok(fs.existsSync(stillRes.aovs.object_id));

    const mp4Path = path.join(tmpDir, 'm3.mp4');
    const mp4Res = await m3.renderVideo(mp4Path, {
      format: 'mp4',
      engine: 'raster',
      backend: 'auto',
      startFrame: 0,
      endFrame: 3,
      aovs: ['depth', 'shadow_catcher'],
      aovFormat: 'exr',
      writeManifest: true,
      session,
    });
    assert.equal(mp4Res.frame_count, 4);
    assert.ok(fs.readFileSync(mp4Path).includes(Buffer.from('ftyp')));

    const webmaPath = path.join(tmpDir, 'm3_alpha.webm');
    const webmaRes = await m3.renderVideo(webmaPath, {
      format: 'webm_alpha',
      engine: 'raster',
      backend: 'cpu',
      startFrame: 0,
      endFrame: 3,
      session,
    });
    assert.equal(webmaRes.frame_count, 4);
    assert.deepEqual([...fs.readFileSync(webmaPath).subarray(0, 4)], [0x1a, 0x45, 0xdf, 0xa3]);

    const pv = await m3.preview({ engine: 'raster', backend: 'cpu', session });
    try {
      const rHtml = await fetch(`${pv.url}/`);
      assert.equal(rHtml.status, 200);
      assert.ok((await rHtml.text()).includes('prismx Viewport'));
      const rDiag = await fetch(`${pv.url}/api/diagnostics?frame=0`);
      assert.equal(rDiag.status, 200);
      const rFrame = await fetch(`${pv.url}/api/frame`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame: 0, engine: 'raster', aov: 'depth' }),
      });
      assert.equal(rFrame.status, 200);
      const buf = Buffer.from(await rFrame.arrayBuffer());
      assert.deepEqual([...buf.subarray(0, 4)], [0x89, 0x50, 0x4e, 0x47]);
      const rPut = await fetch(`${pv.url}/api/scene`, { method: 'PUT', body: '{}' });
      assert.equal(rPut.status, 405);
    } finally {
      await pv.close();
    }
  } finally {
    await session.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
