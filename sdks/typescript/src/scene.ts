import path from 'node:path';
import { invokeEngine, PrismxSession } from './runtime.js';
import type {
  AlignAnchor,
  AlignAxis,
  AssetInspectReport,
  FramingReport,
  HostProbeReport,
  OutputFormat,
  RenderBackend,
  RenderEngine,
  RenderStillResult,
  SpatialReport,
  ToneMapper,
  UpAxis,
  ValidateResult,
  Vec3,
  Vec4,
} from './types.js';

export async function probe(options?: { session?: PrismxSession }): Promise<HostProbeReport> {
  return invokeEngine<HostProbeReport>({ op: 'probe' }, options);
}

export async function inspectAsset(
  assetPath: string,
  options?: { upAxis?: UpAxis; session?: PrismxSession },
): Promise<AssetInspectReport> {
  return invokeEngine<AssetInspectReport>(
    {
      op: 'inspect_asset',
      path: assetPath,
      up_axis: options?.upAxis ?? 'y_up',
    },
    { session: options?.session },
  );
}

export interface SceneOptions {
  id?: string;
  width?: number;
  height?: number;
}

export interface TransformInput {
  position?: Vec3;
  rotationDeg?: Vec3;
  scale?: Vec3;
  forwardAxis?: Vec3;
  visible?: boolean;
  isStaticSupport?: boolean;
  material?: string;
}

export class Scene {
  id: string;
  width: number;
  height: number;
  environment: Record<string, unknown>;
  camera: Record<string, unknown>;
  lights: Array<Record<string, unknown>> = [];
  materials: Record<string, Record<string, unknown>> = {};
  objects: Array<Record<string, unknown>> = [];
  constraints: Array<Record<string, unknown>> = [];

  constructor(options: SceneOptions = {}) {
    this.id = options.id ?? 'scene';
    this.width = options.width ?? 1280;
    this.height = options.height ?? 720;
    this.environment = {
      type: 'gradient',
      zenith: [0.25, 0.42, 0.72],
      horizon: [0.65, 0.73, 0.84],
      ground: [0.12, 0.11, 0.10],
    };
    this.camera = {
      position: [0.0, 1.5, 4.0],
      target: [0.0, 0.5, 0.0],
      up: [0.0, 1.0, 0.0],
      fov_y_deg: 45.0,
      near: 0.05,
      far: 500.0,
    };
  }

  setCamera(opts: {
    position: Vec3;
    target: Vec3;
    up?: Vec3;
    fovYDeg?: number;
    near?: number;
    far?: number;
  }): this {
    this.camera = {
      position: opts.position,
      target: opts.target,
      up: opts.up ?? [0.0, 1.0, 0.0],
      fov_y_deg: opts.fovYDeg ?? 45.0,
      near: opts.near ?? 0.05,
      far: opts.far ?? 500.0,
    };
    return this;
  }

  setEnvironmentSolid(color: Vec3): this {
    this.environment = { type: 'solid', color };
    return this;
  }

  setEnvironmentTransparent(): this {
    this.environment = { type: 'transparent' };
    return this;
  }

  setEnvironmentGradient(opts: { zenith: Vec3; horizon: Vec3; ground: Vec3 }): this {
    this.environment = { type: 'gradient', ...opts };
    return this;
  }

  setEnvironmentHdri(hdriPath: string, opts?: { intensity?: number; rotationDeg?: number }): this {
    this.environment = {
      type: 'hdri',
      path: hdriPath,
      intensity: opts?.intensity ?? 1.0,
      rotation_deg: opts?.rotationDeg ?? 0.0,
    };
    return this;
  }

  addMaterial(
    materialId: string,
    opts?: {
      baseColor?: Vec4 | Vec3;
      metallic?: number;
      roughness?: number;
      emissive?: Vec3;
      ior?: number;
      transmission?: number;
      clearcoat?: number;
      baseColorTexture?: string | null;
    },
  ): this {
    const rawColor = opts?.baseColor ?? [0.8, 0.8, 0.8, 1.0];
    const baseColor: Vec4 = rawColor.length === 3 ? [rawColor[0], rawColor[1], rawColor[2], 1.0] : rawColor;
    this.materials[materialId] = {
      base_color: baseColor,
      metallic: opts?.metallic ?? 0.0,
      roughness: opts?.roughness ?? 0.5,
      emissive: opts?.emissive ?? [0.0, 0.0, 0.0],
      ior: opts?.ior ?? 1.5,
      transmission: opts?.transmission ?? 0.0,
      clearcoat: opts?.clearcoat ?? 0.0,
      base_color_texture: opts?.baseColorTexture ?? null,
    };
    return this;
  }

  addDirectionalLight(opts: { direction: Vec3; color?: Vec3; intensity?: number }): this {
    this.lights.push({
      type: 'directional',
      direction: opts.direction,
      color: opts.color ?? [1.0, 1.0, 1.0],
      intensity: opts.intensity ?? 1.0,
    });
    return this;
  }

  addPointLight(opts: { position: Vec3; color?: Vec3; intensity?: number }): this {
    this.lights.push({
      type: 'point',
      position: opts.position,
      color: opts.color ?? [1.0, 1.0, 1.0],
      intensity: opts.intensity ?? 1.0,
    });
    return this;
  }

  addSpotLight(opts: {
    position: Vec3;
    target: Vec3;
    color?: Vec3;
    intensity?: number;
    innerConeDeg?: number;
    outerConeDeg?: number;
  }): this {
    this.lights.push({
      type: 'spot',
      position: opts.position,
      target: opts.target,
      color: opts.color ?? [1.0, 1.0, 1.0],
      intensity: opts.intensity ?? 1.0,
      inner_cone_deg: opts.innerConeDeg ?? 20.0,
      outer_cone_deg: opts.outerConeDeg ?? 35.0,
    });
    return this;
  }

  addAreaLight(opts: {
    position: Vec3;
    target: Vec3;
    width: number;
    height: number;
    color?: Vec3;
    intensity?: number;
  }): this {
    this.lights.push({
      type: 'area',
      position: opts.position,
      target: opts.target,
      width: opts.width,
      height: opts.height,
      color: opts.color ?? [1.0, 1.0, 1.0],
      intensity: opts.intensity ?? 1.0,
    });
    return this;
  }

  private addObject(id: string, geometry: Record<string, unknown>, opts?: TransformInput): this {
    this.objects.push({
      id,
      geometry,
      material: opts?.material ?? null,
      transform: {
        position: opts?.position ?? [0.0, 0.0, 0.0],
        rotation_deg: opts?.rotationDeg ?? [0.0, 0.0, 0.0],
        scale: opts?.scale ?? [1.0, 1.0, 1.0],
      },
      forward_axis: opts?.forwardAxis ?? [0.0, 0.0, 1.0],
      visible: opts?.visible ?? true,
      is_static_support: opts?.isStaticSupport ?? false,
    });
    return this;
  }

  addBox(id: string, opts?: { size?: Vec3 } & TransformInput): this {
    return this.addObject(id, { type: 'box', size: opts?.size ?? [1.0, 1.0, 1.0] }, opts);
  }

  addSphere(id: string, opts?: { radius?: number; segments?: number; rings?: number } & TransformInput): this {
    return this.addObject(
      id,
      { type: 'sphere', radius: opts?.radius ?? 0.5, segments: opts?.segments ?? 32, rings: opts?.rings ?? 16 },
      opts,
    );
  }

  addCylinder(
    id: string,
    opts?: { radiusTop?: number; radiusBottom?: number; height?: number; segments?: number } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'cylinder',
        radius_top: opts?.radiusTop ?? 0.5,
        radius_bottom: opts?.radiusBottom ?? 0.5,
        height: opts?.height ?? 1.0,
        segments: opts?.segments ?? 32,
      },
      opts,
    );
  }

  addPlane(id: string, opts?: { width?: number; depth?: number } & TransformInput): this {
    return this.addObject(
      id,
      { type: 'plane', width: opts?.width ?? 10.0, depth: opts?.depth ?? 10.0 },
      { isStaticSupport: opts?.isStaticSupport ?? true, ...opts },
    );
  }

  addCone(id: string, opts?: { radius?: number; height?: number; segments?: number } & TransformInput): this {
    return this.addObject(
      id,
      { type: 'cone', radius: opts?.radius ?? 0.5, height: opts?.height ?? 1.0, segments: opts?.segments ?? 32 },
      opts,
    );
  }

  addTorus(
    id: string,
    opts?: {
      majorRadius?: number;
      minorRadius?: number;
      majorSegments?: number;
      minorSegments?: number;
    } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'torus',
        major_radius: opts?.majorRadius ?? 0.75,
        minor_radius: opts?.minorRadius ?? 0.25,
        major_segments: opts?.majorSegments ?? 32,
        minor_segments: opts?.minorSegments ?? 16,
      },
      opts,
    );
  }

  addGltf(id: string, assetPath: string, opts?: { node?: string | null; upAxis?: UpAxis } & TransformInput): this {
    return this.addObject(
      id,
      { type: 'gltf', path: assetPath, node: opts?.node ?? null, up_axis: opts?.upAxis ?? 'y_up' },
      opts,
    );
  }

  addObj(id: string, assetPath: string, opts?: { upAxis?: UpAxis } & TransformInput): this {
    return this.addObject(id, { type: 'obj', path: assetPath, up_axis: opts?.upAxis ?? 'y_up' }, opts);
  }

  placeOn(objectId: string, targetId: string, opts?: { offsetY?: number; alignXz?: boolean }): this {
    this.constraints.push({
      type: 'place_on',
      object_id: objectId,
      target_id: targetId,
      offset_y: opts?.offsetY ?? 0.0,
      align_xz: opts?.alignXz ?? false,
    });
    return this;
  }

  alignTo(objectId: string, targetId: string, opts: { axis: AlignAxis; anchor?: AlignAnchor }): this {
    this.constraints.push({
      type: 'align_to',
      object_id: objectId,
      target_id: targetId,
      axis: opts.axis,
      anchor: opts.anchor ?? 'center',
    });
    return this;
  }

  faceToward(objectId: string, opts: { targetId?: string; point?: Vec3 }): this {
    this.constraints.push({
      type: 'face_toward',
      object_id: objectId,
      target_id: opts.targetId ?? null,
      point: opts.point ?? null,
    });
    return this;
  }

  toIr(): Record<string, unknown> {
    return {
      id: this.id,
      width: this.width,
      height: this.height,
      environment: this.environment,
      camera: this.camera,
      lights: this.lights,
      materials: this.materials,
      objects: this.objects,
      constraints: this.constraints,
    };
  }

  async validate(options?: { session?: PrismxSession }): Promise<ValidateResult> {
    return invokeEngine<ValidateResult>({ op: 'validate', scene: this.toIr() }, options);
  }

  async inspectSpatial(options?: { session?: PrismxSession }): Promise<SpatialReport> {
    return invokeEngine<SpatialReport>({ op: 'inspect_spatial', scene: this.toIr() }, options);
  }

  async inspectFraming(options?: {
    rayGridWidth?: number;
    rayGridHeight?: number;
    session?: PrismxSession;
  }): Promise<FramingReport> {
    return invokeEngine<FramingReport>(
      {
        op: 'inspect_framing',
        scene: this.toIr(),
        ray_grid_width: options?.rayGridWidth ?? 160,
        ray_grid_height: options?.rayGridHeight ?? 90,
      },
      { session: options?.session },
    );
  }

  async renderStill(
    outputPath: string,
    opts?: {
      engine?: RenderEngine;
      backend?: RenderBackend;
      samples?: number;
      maxBounces?: number;
      seed?: number;
      indirectClamp?: number;
      toneMapper?: ToneMapper;
      format?: OutputFormat;
      session?: PrismxSession;
    },
  ): Promise<RenderStillResult> {
    const ext = path.extname(outputPath).toLowerCase();
    const format: OutputFormat = opts?.format ?? (ext === '.exr' ? 'exr' : 'png');
    return invokeEngine<RenderStillResult>(
      {
        op: 'render_still',
        scene: this.toIr(),
        options: {
          engine: opts?.engine ?? 'raster',
          backend: opts?.backend ?? 'auto',
          samples: opts?.samples ?? 32,
          max_bounces: opts?.maxBounces ?? 6,
          seed: opts?.seed ?? 0,
          indirect_clamp: opts?.indirectClamp ?? 10.0,
          tone_mapper: opts?.toneMapper ?? 'agx',
          format,
          output_path: outputPath,
        },
      },
      { session: opts?.session },
    );
  }
}
