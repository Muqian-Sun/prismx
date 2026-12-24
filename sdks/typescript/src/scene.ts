import path from 'node:path';
import { invokeEngine, PrismxSession } from './runtime.js';
import type {
  AlignAnchor,
  AlignAxis,
  AovPass,
  AssetInspectReport,
  BakePhysicsReport,
  CsgOp,
  EasingInput,
  FramingReport,
  HostProbeReport,
  LightingReport,
  OutputFormat,
  PreviewInfo,
  ProceduralTextureSpec,
  RenderBackend,
  RenderEngine,
  RenderStillResult,
  RenderVideoResult,
  RigidBodyType,
  SettleReport,
  SpatialReport,
  TimelineReport,
  ToneMapper,
  UpAxis,
  ValidateResult,
  Vec2,
  Vec3,
  Vec4,
  VideoFormat,
} from './types.js';

export class PreviewHandle {
  readonly url: string;
  readonly host: string;
  readonly port: number;
  private readonly session: PrismxSession;
  private readonly ownsSession: boolean;
  private closed = false;

  constructor(info: PreviewInfo, session: PrismxSession, ownsSession: boolean) {
    this.url = info.url;
    this.host = info.host;
    this.port = info.port;
    this.session = session;
    this.ownsSession = ownsSession;
  }

  async stop(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    try {
      await invokeEngine({ op: 'stop_preview' }, { session: this.session });
    } finally {
      if (this.ownsSession) {
        await this.session.close();
      }
    }
  }

  async close(): Promise<void> {
    await this.stop();
  }
}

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
  isShadowCatcher?: boolean;
  material?: string;
  instances?: Array<Record<string, unknown>>;
  arrayPattern?: Record<string, unknown> | null;
  rigidBody?: Record<string, unknown> | null;
  animationClip?: string | null;
  animationTimeS?: number | null;
  morphWeights?: number[];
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
  timeline: Record<string, unknown> = { fps: 24.0, duration_s: 0.0 };
  animations: Array<Record<string, unknown>> = [];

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
    focalLengthMm?: number | null;
    sensorHeightMm?: number;
    fStop?: number | null;
    focusDistanceM?: number | null;
    focusTargetId?: string | null;
    shutterAngleDeg?: number;
  }): this {
    this.camera = {
      position: opts.position,
      target: opts.target,
      up: opts.up ?? [0.0, 1.0, 0.0],
      fov_y_deg: opts.fovYDeg ?? 45.0,
      near: opts.near ?? 0.05,
      far: opts.far ?? 500.0,
      focal_length_mm: opts.focalLengthMm ?? null,
      sensor_height_mm: opts.sensorHeightMm ?? 24.0,
      f_stop: opts.fStop ?? null,
      focus_distance_m: opts.focusDistanceM ?? null,
      focus_target_id: opts.focusTargetId ?? null,
      shutter_angle_deg: opts.shutterAngleDeg ?? 0.0,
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
      subsurface?: number;
      subsurfaceColor?: Vec3 | null;
      sheen?: number;
      sheenTint?: Vec3;
      baseColorTexture?: string | null;
      proceduralTexture?: ProceduralTextureSpec | null;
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
      subsurface: opts?.subsurface ?? 0.0,
      subsurface_color: opts?.subsurfaceColor ?? null,
      sheen: opts?.sheen ?? 0.0,
      sheen_tint: opts?.sheenTint ?? [1.0, 1.0, 1.0],
      base_color_texture: opts?.baseColorTexture ?? null,
      procedural_texture: opts?.proceduralTexture ?? null,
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

  private static polarPos(target: Vec3, distance: number, azimuthDeg: number, elevationDeg: number): Vec3 {
    const az = (azimuthDeg * Math.PI) / 180.0;
    const el = (elevationDeg * Math.PI) / 180.0;
    const cosEl = Math.cos(el);
    return [
      target[0] + distance * Math.sin(az) * cosEl,
      target[1] + distance * Math.sin(el),
      target[2] + distance * Math.cos(az) * cosEl,
    ];
  }

  addThreePointLighting(opts?: {
    target?: Vec3;
    distance?: number;
    keyIntensity?: number;
    fillRatio?: number;
    rimRatio?: number;
    warmKeyColor?: Vec3;
    coolFillColor?: Vec3;
    rimColor?: Vec3;
    rigAzimuthDeg?: number;
  }): this {
    const tgt: Vec3 = opts?.target ?? [0.0, 0.5, 0.0];
    const d = Math.max(opts?.distance ?? 4.0, 0.25);
    const keyInt = opts?.keyIntensity ?? 22.0;
    const fillRatio = opts?.fillRatio ?? 0.35;
    const rimRatio = opts?.rimRatio ?? 0.65;
    const azOff = opts?.rigAzimuthDeg ?? 0.0;
    const keyScale = 0.45;
    const fillScale = 0.60;
    const rimScale = 0.35;

    this.addAreaLight({
      position: Scene.polarPos(tgt, d, 40.0 + azOff, 38.0),
      target: tgt,
      width: keyScale * d,
      height: keyScale * d,
      color: opts?.warmKeyColor ?? [1.0, 0.96, 0.90],
      intensity: keyInt,
    });
    this.addAreaLight({
      position: Scene.polarPos(tgt, d, -48.0 + azOff, 18.0),
      target: tgt,
      width: fillScale * d,
      height: fillScale * d,
      color: opts?.coolFillColor ?? [0.75, 0.86, 1.0],
      intensity: keyInt * fillRatio * (keyScale / fillScale) ** 2,
    });
    this.addAreaLight({
      position: Scene.polarPos(tgt, d, 155.0 + azOff, 45.0),
      target: tgt,
      width: rimScale * d,
      height: rimScale * d,
      color: opts?.rimColor ?? [0.95, 0.98, 1.0],
      intensity: keyInt * rimRatio * (keyScale / rimScale) ** 2,
    });
    return this;
  }

  addStudioSoftboxLighting(opts?: {
    target?: Vec3;
    distance?: number;
    intensity?: number;
    overheadRatio?: number;
    sideFillRatio?: number;
    color?: Vec3;
  }): this {
    const tgt: Vec3 = opts?.target ?? [0.0, 0.5, 0.0];
    const d = Math.max(opts?.distance ?? 3.5, 0.25);
    const baseInt = opts?.intensity ?? 18.0;
    const overheadRatio = opts?.overheadRatio ?? 0.6;
    const sideFillRatio = opts?.sideFillRatio ?? 0.45;
    const color: Vec3 = opts?.color ?? [1.0, 0.99, 0.97];

    this.addAreaLight({
      position: Scene.polarPos(tgt, d, -55.0, 28.0),
      target: tgt,
      width: 0.65 * d,
      height: 0.65 * d,
      color,
      intensity: baseInt,
    });
    this.addAreaLight({
      position: Scene.polarPos(tgt, d, 55.0, 28.0),
      target: tgt,
      width: 0.65 * d,
      height: 0.65 * d,
      color,
      intensity: baseInt * sideFillRatio,
    });
    this.addAreaLight({
      position: Scene.polarPos(tgt, d, 0.0, 82.0),
      target: tgt,
      width: 0.85 * d,
      height: 0.55 * d,
      color,
      intensity: baseInt * overheadRatio,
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
      is_shadow_catcher: opts?.isShadowCatcher ?? false,
      instances: opts?.instances ?? [],
      array_pattern: opts?.arrayPattern ?? null,
      rigid_body: opts?.rigidBody ?? null,
      animation_clip: opts?.animationClip ?? null,
      animation_time_s: opts?.animationTimeS ?? null,
      morph_weights: opts?.morphWeights ?? [],
    });
    return this;
  }

  setShadowCatcher(objectId: string, enabled = true): this {
    const obj = this.objects.find((o) => o.id === objectId);
    if (!obj) throw new Error(`unknown object '${objectId}'`);
    obj.is_shadow_catcher = enabled;
    return this;
  }

  setRigidBody(
    objectId: string,
    opts?: {
      bodyType?: RigidBodyType;
      mass?: number;
      restitution?: number;
      friction?: number;
      linearDamping?: number;
      angularDamping?: number;
      initialLinearVelocity?: Vec3;
      initialAngularVelocity?: Vec3;
    },
  ): this {
    const obj = this.objects.find((o) => o.id === objectId);
    if (!obj) throw new Error(`unknown object '${objectId}'`);
    obj.rigid_body = {
      body_type: opts?.bodyType ?? 'dynamic',
      mass: opts?.mass ?? 1.0,
      restitution: opts?.restitution ?? 0.15,
      friction: opts?.friction ?? 0.6,
      linear_damping: opts?.linearDamping ?? 0.0,
      angular_damping: opts?.angularDamping ?? 0.0,
      initial_linear_velocity: opts?.initialLinearVelocity ?? [0.0, 0.0, 0.0],
      initial_angular_velocity: opts?.initialAngularVelocity ?? [0.0, 0.0, 0.0],
    };
    return this;
  }

  setArrayPattern(objectId: string, pattern: Record<string, unknown>): this {
    const obj = this.objects.find((o) => o.id === objectId);
    if (!obj) throw new Error(`unknown object '${objectId}'`);
    obj.array_pattern = pattern;
    return this;
  }

  addExtrude(
    id: string,
    profile: Vec2[],
    opts?: { holes?: Vec2[][]; depth?: number; bevelSize?: number; bevelSegments?: number } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'extrude',
        profile,
        holes: opts?.holes ?? [],
        depth: opts?.depth ?? 0.2,
        bevel_size: opts?.bevelSize ?? 0.0,
        bevel_segments: opts?.bevelSegments ?? 2,
      },
      opts,
    );
  }

  addLathe(
    id: string,
    profile: Vec2[],
    opts?: { segments?: number; phiStartDeg?: number; phiLengthDeg?: number } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'lathe',
        profile,
        segments: opts?.segments ?? 32,
        phi_start_deg: opts?.phiStartDeg ?? 0.0,
        phi_length_deg: opts?.phiLengthDeg ?? 360.0,
      },
      opts,
    );
  }

  addSweep(
    id: string,
    profile: Vec2[],
    sweepPath: Vec3[],
    opts?: { closedPath?: boolean; scaleEnd?: number; twistDeg?: number } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'sweep',
        profile,
        path: sweepPath,
        closed_path: opts?.closedPath ?? false,
        scale_end: opts?.scaleEnd ?? 1.0,
        twist_deg: opts?.twistDeg ?? 0.0,
      },
      opts,
    );
  }

  addBevelBox(
    id: string,
    opts?: { size?: Vec3; bevelRadius?: number; bevelSegments?: number } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'bevel_box',
        size: opts?.size ?? [1.0, 1.0, 1.0],
        bevel_radius: opts?.bevelRadius ?? 0.05,
        bevel_segments: opts?.bevelSegments ?? 2,
      },
      opts,
    );
  }

  addText3d(
    id: string,
    text: string,
    opts?: {
      fontPath?: string | null;
      fontFamily?: string | null;
      sizeM?: number;
      depth?: number;
      bevelSize?: number;
      curveSteps?: number;
      letterSpacing?: number;
    } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'text_3d',
        text,
        font_path: opts?.fontPath ?? null,
        font_family: opts?.fontFamily ?? null,
        size_m: opts?.sizeM ?? 1.0,
        depth: opts?.depth ?? 0.2,
        bevel_size: opts?.bevelSize ?? 0.0,
        curve_steps: opts?.curveSteps ?? 8,
        letter_spacing: opts?.letterSpacing ?? 0.0,
      },
      opts,
    );
  }

  addCsg(
    id: string,
    op: CsgOp,
    leftGeometry: Record<string, unknown>,
    rightGeometry: Record<string, unknown>,
    opts?: {
      leftPosition?: Vec3;
      leftRotationDeg?: Vec3;
      leftScale?: Vec3;
      rightPosition?: Vec3;
      rightRotationDeg?: Vec3;
      rightScale?: Vec3;
    } & TransformInput,
  ): this {
    return this.addObject(
      id,
      {
        type: 'csg',
        op,
        left: {
          geometry: leftGeometry,
          transform: {
            position: opts?.leftPosition ?? [0.0, 0.0, 0.0],
            rotation_deg: opts?.leftRotationDeg ?? [0.0, 0.0, 0.0],
            scale: opts?.leftScale ?? [1.0, 1.0, 1.0],
          },
        },
        right: {
          geometry: rightGeometry,
          transform: {
            position: opts?.rightPosition ?? [0.0, 0.0, 0.0],
            rotation_deg: opts?.rightRotationDeg ?? [0.0, 0.0, 0.0],
            scale: opts?.rightScale ?? [1.0, 1.0, 1.0],
          },
        },
      },
      opts,
    );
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

  setTimeline(opts?: { fps?: number; durationS?: number }): this {
    this.timeline = {
      fps: opts?.fps ?? 24.0,
      duration_s: opts?.durationS ?? 0.0,
    };
    return this;
  }

  private static normalizeEasing(easing?: EasingInput): Record<string, unknown> {
    if (!easing) return { type: 'linear' };
    return typeof easing === 'string' ? { type: easing } : easing;
  }

  private static normalizeKeyframes<T>(
    keyframes: Array<{ timeS: number; value: T; easing?: EasingInput }>,
  ): Array<Record<string, unknown>> {
    return keyframes.map((kf) => ({
      time_s: kf.timeS,
      value: kf.value,
      easing: Scene.normalizeEasing(kf.easing),
    }));
  }

  animateObjectPosition(
    objectId: string,
    keyframes: Array<{ timeS: number; value: Vec3; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'object_position',
      object_id: objectId,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateObjectRotation(
    objectId: string,
    keyframes: Array<{ timeS: number; value: Vec3; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'object_rotation_deg',
      object_id: objectId,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateObjectScale(
    objectId: string,
    keyframes: Array<{ timeS: number; value: Vec3; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'object_scale',
      object_id: objectId,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateMorphWeight(
    objectId: string,
    targetIndex: number,
    keyframes: Array<{ timeS: number; value: number; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'object_morph_weight',
      object_id: objectId,
      target_index: targetIndex,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateMaterialColor(
    materialId: string,
    keyframes: Array<{ timeS: number; value: Vec4; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'material_base_color',
      material_id: materialId,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateMaterialRoughness(
    materialId: string,
    keyframes: Array<{ timeS: number; value: number; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'material_roughness',
      material_id: materialId,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateLightIntensity(
    lightIndex: number,
    keyframes: Array<{ timeS: number; value: number; easing?: EasingInput }>,
  ): this {
    this.animations.push({
      type: 'light_intensity',
      light_index: lightIndex,
      keyframes: Scene.normalizeKeyframes(keyframes),
    });
    return this;
  }

  animateCameraPosition(keyframes: Array<{ timeS: number; value: Vec3; easing?: EasingInput }>): this {
    this.animations.push({ type: 'camera_position', keyframes: Scene.normalizeKeyframes(keyframes) });
    return this;
  }

  animateCameraTarget(keyframes: Array<{ timeS: number; value: Vec3; easing?: EasingInput }>): this {
    this.animations.push({ type: 'camera_target', keyframes: Scene.normalizeKeyframes(keyframes) });
    return this;
  }

  animateCameraFocalLength(keyframes: Array<{ timeS: number; value: number; easing?: EasingInput }>): this {
    this.animations.push({ type: 'camera_focal_length', keyframes: Scene.normalizeKeyframes(keyframes) });
    return this;
  }

  animateCameraOrbit(opts?: {
    target?: Vec3;
    radius?: number;
    elevationDeg?: number;
    startAzimuthDeg?: number;
    endAzimuthDeg?: number;
    startTimeS?: number;
    endTimeS?: number;
    easing?: EasingInput;
  }): this {
    this.animations.push({
      type: 'camera_orbit',
      target: opts?.target ?? [0.0, 0.5, 0.0],
      radius: opts?.radius ?? 4.0,
      elevation_deg: opts?.elevationDeg ?? 20.0,
      start_azimuth_deg: opts?.startAzimuthDeg ?? 0.0,
      end_azimuth_deg: opts?.endAzimuthDeg ?? 360.0,
      start_time_s: opts?.startTimeS ?? 0.0,
      end_time_s: opts?.endTimeS ?? 2.0,
      easing: Scene.normalizeEasing(opts?.easing),
    });
    return this;
  }

  animateCameraSpline(
    points: Vec3[],
    opts?: { startTimeS?: number; endTimeS?: number; closed?: boolean; easing?: EasingInput },
  ): this {
    this.animations.push({
      type: 'camera_spline',
      points,
      start_time_s: opts?.startTimeS ?? 0.0,
      end_time_s: opts?.endTimeS ?? 2.0,
      closed: opts?.closed ?? false,
      easing: Scene.normalizeEasing(opts?.easing),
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
      timeline: this.timeline,
      animations: this.animations,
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

  async inspectLighting(options?: {
    samples?: number;
    width?: number;
    height?: number;
    backend?: RenderBackend;
    session?: PrismxSession;
  }): Promise<LightingReport> {
    return invokeEngine<LightingReport>(
      {
        op: 'inspect_lighting',
        scene: this.toIr(),
        samples: options?.samples ?? 4,
        width: options?.width ?? 160,
        height: options?.height ?? 90,
        backend: options?.backend ?? 'auto',
      },
      { session: options?.session },
    );
  }

  async settle(opts?: {
    durationS?: number;
    substepsPerSec?: number;
    gravity?: Vec3;
    apply?: boolean;
    session?: PrismxSession;
  }): Promise<SettleReport> {
    const report = await invokeEngine<SettleReport>(
      {
        op: 'settle_physics',
        scene: this.toIr(),
        duration_s: opts?.durationS ?? 2.5,
        substeps_per_sec: opts?.substepsPerSec ?? 120,
        gravity: opts?.gravity ?? [0.0, -9.81, 0.0],
      },
      { session: opts?.session },
    );
    if (opts?.apply ?? true) {
      const map = new Map(report.objects.map((p) => [p.id, p]));
      for (const obj of this.objects) {
        const settled = map.get(obj.id as string);
        if (settled) {
          const xf = obj.transform as Record<string, unknown>;
          xf.position = settled.position;
          xf.rotation_deg = settled.rotation_deg;
        }
      }
    }
    return report;
  }

  async bakePhysics(opts?: {
    durationS?: number;
    fps?: number;
    substepsPerSec?: number;
    gravity?: Vec3;
    apply?: boolean;
    session?: PrismxSession;
  }): Promise<BakePhysicsReport> {
    const dur = opts?.durationS ?? 2.5;
    const fps = opts?.fps ?? 24.0;
    const report = await invokeEngine<BakePhysicsReport>(
      {
        op: 'bake_physics',
        scene: this.toIr(),
        duration_s: dur,
        fps,
        substeps_per_sec: opts?.substepsPerSec ?? 120,
        gravity: opts?.gravity ?? [0.0, -9.81, 0.0],
      },
      { session: opts?.session },
    );
    if (opts?.apply ?? true) {
      this.animations.push(...report.tracks);
      this.timeline.fps = fps;
      this.timeline.duration_s = Math.max(Number(this.timeline.duration_s ?? 0), dur);
    }
    return report;
  }

  async inspectTimeline(opts?: {
    startFrame?: number;
    endFrame?: number | null;
    fps?: number | null;
    frameStep?: number;
    rayGridWidth?: number;
    rayGridHeight?: number;
    session?: PrismxSession;
  }): Promise<TimelineReport> {
    return invokeEngine<TimelineReport>(
      {
        op: 'inspect_timeline',
        scene: this.toIr(),
        start_frame: opts?.startFrame ?? 0,
        end_frame: opts?.endFrame ?? null,
        fps: opts?.fps ?? null,
        frame_step: opts?.frameStep ?? 1,
        ray_grid_width: opts?.rayGridWidth ?? 128,
        ray_grid_height: opts?.rayGridHeight ?? 72,
      },
      { session: opts?.session },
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
      denoise?: boolean;
      denoiseIterations?: number;
      timeS?: number | null;
      frame?: number | null;
      motionBlurSubframes?: number;
      format?: OutputFormat;
      aovs?: AovPass[];
      aovDir?: string | null;
      writeManifest?: boolean;
      depthMaxM?: number | null;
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
          denoise: opts?.denoise ?? false,
          denoise_iterations: opts?.denoiseIterations ?? 3,
          time_s: opts?.timeS ?? null,
          frame: opts?.frame ?? null,
          motion_blur_subframes: opts?.motionBlurSubframes ?? 1,
          format,
          aovs: opts?.aovs ?? [],
          aov_dir: opts?.aovDir ?? null,
          write_manifest: opts?.writeManifest ?? false,
          depth_max_m: opts?.depthMaxM ?? null,
          output_path: outputPath,
        },
      },
      { session: opts?.session },
    );
  }

  async renderVideo(
    outputPath: string,
    opts?: {
      format?: VideoFormat;
      engine?: RenderEngine;
      backend?: RenderBackend;
      samples?: number;
      maxBounces?: number;
      seed?: number;
      indirectClamp?: number;
      toneMapper?: ToneMapper;
      denoise?: boolean;
      denoiseIterations?: number;
      motionBlurSubframes?: number;
      startFrame?: number;
      endFrame?: number | null;
      fps?: number | null;
      bitrateKbps?: number;
      aovs?: AovPass[];
      aovFormat?: OutputFormat;
      aovDir?: string | null;
      writeManifest?: boolean;
      depthMaxM?: number | null;
      ffmpegPath?: string | null;
      session?: PrismxSession;
    },
  ): Promise<RenderVideoResult> {
    const ext = path.extname(outputPath).toLowerCase();
    const format: VideoFormat = opts?.format ?? (ext === '.webm' ? 'webm' : 'mp4');
    return invokeEngine<RenderVideoResult>(
      {
        op: 'render_video',
        scene: this.toIr(),
        options: {
          engine: opts?.engine ?? 'raster',
          backend: opts?.backend ?? 'auto',
          samples: opts?.samples ?? 16,
          max_bounces: opts?.maxBounces ?? 4,
          seed: opts?.seed ?? 0,
          indirect_clamp: opts?.indirectClamp ?? 10.0,
          tone_mapper: opts?.toneMapper ?? 'agx',
          denoise: opts?.denoise ?? false,
          denoise_iterations: opts?.denoiseIterations ?? 3,
          motion_blur_subframes: opts?.motionBlurSubframes ?? 1,
          format,
          output_path: outputPath,
          start_frame: opts?.startFrame ?? 0,
          end_frame: opts?.endFrame ?? null,
          fps: opts?.fps ?? null,
          bitrate_kbps: opts?.bitrateKbps ?? 4000,
          aovs: opts?.aovs ?? [],
          aov_format: opts?.aovFormat ?? 'png',
          aov_dir: opts?.aovDir ?? null,
          write_manifest: opts?.writeManifest ?? false,
          depth_max_m: opts?.depthMaxM ?? null,
          ffmpeg_path: opts?.ffmpegPath ?? null,
        },
      },
      { session: opts?.session },
    );
  }

  async preview(opts?: {
    host?: string;
    port?: number;
    engine?: RenderEngine;
    backend?: RenderBackend;
    session?: PrismxSession;
  }): Promise<PreviewHandle> {
    const owns = !opts?.session;
    const session = opts?.session ?? new PrismxSession();
    try {
      const info = await invokeEngine<PreviewInfo>(
        {
          op: 'start_preview',
          scene: this.toIr(),
          host: opts?.host ?? '127.0.0.1',
          port: opts?.port ?? 0,
          engine: opts?.engine ?? 'raster',
          backend: opts?.backend ?? 'auto',
        },
        { session },
      );
      return new PreviewHandle(info, session, owns);
    } catch (err) {
      if (owns) {
        await session.close();
      }
      throw err;
    }
  }
}
