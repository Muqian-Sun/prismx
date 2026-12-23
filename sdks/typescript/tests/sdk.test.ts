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
  } finally {
    await session.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
