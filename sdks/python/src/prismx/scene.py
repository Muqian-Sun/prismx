"""Declarative 3D Scene builder and inspection/render entry points for prismx."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from ._runtime import PrismxSession, _invoke_engine
from .types import (
    AlignAnchor,
    AlignAxis,
    AovPass,
    AssetInspectReport,
    BakePhysicsReport,
    CsgOp,
    EasingName,
    FramingReport,
    HostProbeReport,
    LightingReport,
    OutputFormat,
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
    VideoFormat,
)


class PreviewHandle:
    """Handle to a running local read-only browser preview HTTP server."""

    def __init__(
        self,
        *,
        url: str,
        host: str,
        port: int,
        session: PrismxSession,
        owns_session: bool,
    ) -> None:
        self.url = url
        self.host = host
        self.port = port
        self._session = session
        self._owns_session = owns_session
        self._closed = False

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _invoke_engine({"op": "stop_preview"}, session=self._session)
        finally:
            if self._owns_session:
                self._session.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> PreviewHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def probe(*, session: PrismxSession | None = None) -> HostProbeReport:
    return _invoke_engine({"op": "probe"}, session=session)  # type: ignore[return-value]


def inspect_asset(
    path: str | Path,
    *,
    up_axis: UpAxis = "y_up",
    session: PrismxSession | None = None,
) -> AssetInspectReport:
    return _invoke_engine(  # type: ignore[return-value]
        {"op": "inspect_asset", "path": str(Path(path)), "up_axis": up_axis},
        session=session,
    )


class Scene:
    def __init__(
        self,
        *,
        scene_id: str = "scene",
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.id = scene_id
        self.width = int(width)
        self.height = int(height)
        self.environment: dict[str, Any] = {
            "type": "gradient",
            "zenith": [0.25, 0.42, 0.72],
            "horizon": [0.65, 0.73, 0.84],
            "ground": [0.12, 0.11, 0.10],
        }
        self.camera: dict[str, Any] = {
            "position": [0.0, 1.5, 4.0],
            "target": [0.0, 0.5, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": 45.0,
            "near": 0.05,
            "far": 500.0,
        }
        self.lights: list[dict[str, Any]] = []
        self.materials: dict[str, dict[str, Any]] = {}
        self.objects: list[dict[str, Any]] = []
        self.constraints: list[dict[str, Any]] = []
        self.timeline: dict[str, Any] = {"fps": 24.0, "duration_s": 0.0}
        self.animations: list[dict[str, Any]] = []

    def set_camera(
        self,
        *,
        position: Sequence[float],
        target: Sequence[float],
        up: Sequence[float] = (0.0, 1.0, 0.0),
        fov_y_deg: float = 45.0,
        near: float = 0.05,
        far: float = 500.0,
        focal_length_mm: float | None = None,
        sensor_height_mm: float = 24.0,
        f_stop: float | None = None,
        focus_distance_m: float | None = None,
        focus_target_id: str | None = None,
        shutter_angle_deg: float = 0.0,
    ) -> Scene:
        self.camera = {
            "position": [float(v) for v in position],
            "target": [float(v) for v in target],
            "up": [float(v) for v in up],
            "fov_y_deg": float(fov_y_deg),
            "near": float(near),
            "far": float(far),
            "focal_length_mm": float(focal_length_mm) if focal_length_mm is not None else None,
            "sensor_height_mm": float(sensor_height_mm),
            "f_stop": float(f_stop) if f_stop is not None else None,
            "focus_distance_m": float(focus_distance_m) if focus_distance_m is not None else None,
            "focus_target_id": focus_target_id,
            "shutter_angle_deg": float(shutter_angle_deg),
        }
        return self

    def set_environment_solid(self, color: Sequence[float]) -> Scene:
        self.environment = {"type": "solid", "color": [float(v) for v in color]}
        return self

    def set_environment_transparent(self) -> Scene:
        self.environment = {"type": "transparent"}
        return self

    def set_environment_gradient(
        self,
        *,
        zenith: Sequence[float],
        horizon: Sequence[float],
        ground: Sequence[float],
    ) -> Scene:
        self.environment = {
            "type": "gradient",
            "zenith": [float(v) for v in zenith],
            "horizon": [float(v) for v in horizon],
            "ground": [float(v) for v in ground],
        }
        return self

    def set_environment_hdri(
        self,
        path: str | Path,
        *,
        intensity: float = 1.0,
        rotation_deg: float = 0.0,
    ) -> Scene:
        self.environment = {
            "type": "hdri",
            "path": str(Path(path)),
            "intensity": float(intensity),
            "rotation_deg": float(rotation_deg),
        }
        return self

    def add_material(
        self,
        material_id: str,
        *,
        base_color: Sequence[float] = (0.8, 0.8, 0.8, 1.0),
        metallic: float = 0.0,
        roughness: float = 0.5,
        emissive: Sequence[float] = (0.0, 0.0, 0.0),
        ior: float = 1.5,
        transmission: float = 0.0,
        clearcoat: float = 0.0,
        subsurface: float = 0.0,
        subsurface_color: Sequence[float] | None = None,
        sheen: float = 0.0,
        sheen_tint: Sequence[float] = (1.0, 1.0, 1.0),
        base_color_texture: str | Path | None = None,
        procedural_texture: ProceduralTextureSpec | None = None,
    ) -> Scene:
        rgba = [float(v) for v in base_color]
        if len(rgba) == 3:
            rgba.append(1.0)
        self.materials[material_id] = {
            "base_color": rgba,
            "metallic": float(metallic),
            "roughness": float(roughness),
            "emissive": [float(v) for v in emissive],
            "ior": float(ior),
            "transmission": float(transmission),
            "clearcoat": float(clearcoat),
            "subsurface": float(subsurface),
            "subsurface_color": [float(v) for v in subsurface_color] if subsurface_color is not None else None,
            "sheen": float(sheen),
            "sheen_tint": [float(v) for v in sheen_tint],
            "base_color_texture": str(Path(base_color_texture)) if base_color_texture else None,
            "procedural_texture": dict(procedural_texture) if procedural_texture is not None else None,
        }
        return self

    def add_directional_light(
        self,
        *,
        direction: Sequence[float],
        color: Sequence[float] = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
    ) -> Scene:
        self.lights.append(
            {
                "type": "directional",
                "direction": [float(v) for v in direction],
                "color": [float(v) for v in color],
                "intensity": float(intensity),
            }
        )
        return self

    def add_point_light(
        self,
        *,
        position: Sequence[float],
        color: Sequence[float] = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
    ) -> Scene:
        self.lights.append(
            {
                "type": "point",
                "position": [float(v) for v in position],
                "color": [float(v) for v in color],
                "intensity": float(intensity),
            }
        )
        return self

    def add_spot_light(
        self,
        *,
        position: Sequence[float],
        target: Sequence[float],
        color: Sequence[float] = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
        inner_cone_deg: float = 20.0,
        outer_cone_deg: float = 35.0,
    ) -> Scene:
        self.lights.append(
            {
                "type": "spot",
                "position": [float(v) for v in position],
                "target": [float(v) for v in target],
                "color": [float(v) for v in color],
                "intensity": float(intensity),
                "inner_cone_deg": float(inner_cone_deg),
                "outer_cone_deg": float(outer_cone_deg),
            }
        )
        return self

    def add_area_light(
        self,
        *,
        position: Sequence[float],
        target: Sequence[float],
        width: float,
        height: float,
        color: Sequence[float] = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
    ) -> Scene:
        self.lights.append(
            {
                "type": "area",
                "position": [float(v) for v in position],
                "target": [float(v) for v in target],
                "width": float(width),
                "height": float(height),
                "color": [float(v) for v in color],
                "intensity": float(intensity),
            }
        )
        return self

    @staticmethod
    def _polar_pos(target: Sequence[float], distance: float, azimuth_deg: float, elevation_deg: float) -> list[float]:
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        tx, ty, tz = float(target[0]), float(target[1]), float(target[2])
        cos_el = math.cos(el)
        return [
            tx + distance * math.sin(az) * cos_el,
            ty + distance * math.sin(el),
            tz + distance * math.cos(az) * cos_el,
        ]

    def add_three_point_lighting(
        self,
        *,
        target: Sequence[float] = (0.0, 0.5, 0.0),
        distance: float = 4.0,
        key_intensity: float = 22.0,
        fill_ratio: float = 0.35,
        rim_ratio: float = 0.65,
        warm_key_color: Sequence[float] = (1.0, 0.96, 0.90),
        cool_fill_color: Sequence[float] = (0.75, 0.86, 1.0),
        rim_color: Sequence[float] = (0.95, 0.98, 1.0),
        rig_azimuth_deg: float = 0.0,
    ) -> Scene:
        d = max(float(distance), 0.25)
        tgt = [float(v) for v in target]
        key_scale = 0.45
        fill_scale = 0.60
        rim_scale = 0.35
        # Key light (warm softbox 40 deg off-axis, 38 deg elevation)
        self.add_area_light(
            position=self._polar_pos(tgt, d, 40.0 + rig_azimuth_deg, 38.0),
            target=tgt,
            width=key_scale * d,
            height=key_scale * d,
            color=warm_key_color,
            intensity=float(key_intensity),
        )
        # Fill light (cool softbox opposite key)
        fill_intensity = float(key_intensity) * float(fill_ratio) * (key_scale / fill_scale) ** 2
        self.add_area_light(
            position=self._polar_pos(tgt, d, -48.0 + rig_azimuth_deg, 18.0),
            target=tgt,
            width=fill_scale * d,
            height=fill_scale * d,
            color=cool_fill_color,
            intensity=fill_intensity,
        )
        # Rim/back light for subject-background separation
        rim_intensity = float(key_intensity) * float(rim_ratio) * (key_scale / rim_scale) ** 2
        self.add_area_light(
            position=self._polar_pos(tgt, d, 155.0 + rig_azimuth_deg, 45.0),
            target=tgt,
            width=rim_scale * d,
            height=rim_scale * d,
            color=rim_color,
            intensity=rim_intensity,
        )
        return self

    def add_studio_softbox_lighting(
        self,
        *,
        target: Sequence[float] = (0.0, 0.5, 0.0),
        distance: float = 3.5,
        intensity: float = 18.0,
        overhead_ratio: float = 0.6,
        side_fill_ratio: float = 0.45,
        color: Sequence[float] = (1.0, 0.99, 0.97),
    ) -> Scene:
        d = max(float(distance), 0.25)
        tgt = [float(v) for v in target]
        # Primary left studio softbox
        self.add_area_light(
            position=self._polar_pos(tgt, d, -55.0, 28.0),
            target=tgt,
            width=0.65 * d,
            height=0.65 * d,
            color=color,
            intensity=float(intensity),
        )
        # Secondary right side fill softbox
        self.add_area_light(
            position=self._polar_pos(tgt, d, 55.0, 28.0),
            target=tgt,
            width=0.65 * d,
            height=0.65 * d,
            color=color,
            intensity=float(intensity) * float(side_fill_ratio),
        )
        # Overhead top diffuser
        self.add_area_light(
            position=self._polar_pos(tgt, d, 0.0, 82.0),
            target=tgt,
            width=0.85 * d,
            height=0.55 * d,
            color=color,
            intensity=float(intensity) * float(overhead_ratio),
        )
        return self

    def _add_object(
        self,
        object_id: str,
        geometry: dict[str, Any],
        *,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
        is_shadow_catcher: bool = False,
        instances: Sequence[dict[str, Any]] | None = None,
        array_pattern: dict[str, Any] | None = None,
        rigid_body: dict[str, Any] | None = None,
        animation_clip: str | None = None,
        animation_time_s: float | None = None,
        morph_weights: Sequence[float] | None = None,
    ) -> Scene:
        self.objects.append(
            {
                "id": object_id,
                "geometry": geometry,
                "material": material,
                "transform": {
                    "position": [float(v) for v in position],
                    "rotation_deg": [float(v) for v in rotation_deg],
                    "scale": [float(v) for v in scale],
                },
                "forward_axis": [float(v) for v in forward_axis],
                "visible": bool(visible),
                "is_static_support": bool(is_static_support),
                "is_shadow_catcher": bool(is_shadow_catcher),
                "instances": list(instances) if instances else [],
                "array_pattern": dict(array_pattern) if array_pattern is not None else None,
                "rigid_body": dict(rigid_body) if rigid_body is not None else None,
                "animation_clip": animation_clip,
                "animation_time_s": float(animation_time_s) if animation_time_s is not None else None,
                "morph_weights": [float(v) for v in morph_weights] if morph_weights else [],
            }
        )
        return self

    def set_shadow_catcher(self, object_id: str, enabled: bool = True) -> Scene:
        for obj in self.objects:
            if obj["id"] == object_id:
                obj["is_shadow_catcher"] = bool(enabled)
                return self
        raise ValueError(f"unknown object '{object_id}'")

    def set_rigid_body(
        self,
        object_id: str,
        *,
        body_type: RigidBodyType = "dynamic",
        mass: float = 1.0,
        restitution: float = 0.15,
        friction: float = 0.6,
        linear_damping: float = 0.0,
        angular_damping: float = 0.0,
        initial_linear_velocity: Sequence[float] = (0.0, 0.0, 0.0),
        initial_angular_velocity: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Scene:
        for obj in self.objects:
            if obj["id"] == object_id:
                obj["rigid_body"] = {
                    "body_type": body_type,
                    "mass": float(mass),
                    "restitution": float(restitution),
                    "friction": float(friction),
                    "linear_damping": float(linear_damping),
                    "angular_damping": float(angular_damping),
                    "initial_linear_velocity": [float(v) for v in initial_linear_velocity],
                    "initial_angular_velocity": [float(v) for v in initial_angular_velocity],
                }
                return self
        raise ValueError(f"unknown object '{object_id}'")

    def set_array_pattern(self, object_id: str, pattern: dict[str, Any]) -> Scene:
        for obj in self.objects:
            if obj["id"] == object_id:
                obj["array_pattern"] = dict(pattern)
                return self
        raise ValueError(f"unknown object '{object_id}'")

    def add_extrude(
        self,
        object_id: str,
        profile: Sequence[Sequence[float]],
        *,
        holes: Sequence[Sequence[Sequence[float]]] = (),
        depth: float = 0.2,
        bevel_size: float = 0.0,
        bevel_segments: int = 2,
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "extrude",
                "profile": [[float(p[0]), float(p[1])] for p in profile],
                "holes": [[[float(p[0]), float(p[1])] for p in h] for h in holes],
                "depth": float(depth),
                "bevel_size": float(bevel_size),
                "bevel_segments": int(bevel_segments),
            },
            **kwargs,
        )

    def add_lathe(
        self,
        object_id: str,
        profile: Sequence[Sequence[float]],
        *,
        segments: int = 32,
        phi_start_deg: float = 0.0,
        phi_length_deg: float = 360.0,
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "lathe",
                "profile": [[float(p[0]), float(p[1])] for p in profile],
                "segments": int(segments),
                "phi_start_deg": float(phi_start_deg),
                "phi_length_deg": float(phi_length_deg),
            },
            **kwargs,
        )

    def add_sweep(
        self,
        object_id: str,
        profile: Sequence[Sequence[float]],
        path: Sequence[Sequence[float]],
        *,
        closed_path: bool = False,
        scale_end: float = 1.0,
        twist_deg: float = 0.0,
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "sweep",
                "profile": [[float(p[0]), float(p[1])] for p in profile],
                "path": [[float(p[0]), float(p[1]), float(p[2])] for p in path],
                "closed_path": bool(closed_path),
                "scale_end": float(scale_end),
                "twist_deg": float(twist_deg),
            },
            **kwargs,
        )

    def add_bevel_box(
        self,
        object_id: str,
        *,
        size: Sequence[float] = (1.0, 1.0, 1.0),
        bevel_radius: float = 0.05,
        bevel_segments: int = 2,
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "bevel_box",
                "size": [float(v) for v in size],
                "bevel_radius": float(bevel_radius),
                "bevel_segments": int(bevel_segments),
            },
            **kwargs,
        )

    def add_text3d(
        self,
        object_id: str,
        text: str,
        *,
        font_path: str | Path | None = None,
        font_family: str | None = None,
        size_m: float = 1.0,
        depth: float = 0.2,
        bevel_size: float = 0.0,
        curve_steps: int = 8,
        letter_spacing: float = 0.0,
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "text_3d",
                "text": str(text),
                "font_path": str(Path(font_path)) if font_path else None,
                "font_family": font_family,
                "size_m": float(size_m),
                "depth": float(depth),
                "bevel_size": float(bevel_size),
                "curve_steps": int(curve_steps),
                "letter_spacing": float(letter_spacing),
            },
            **kwargs,
        )

    def add_csg(
        self,
        object_id: str,
        op: CsgOp,
        left_geometry: dict[str, Any],
        right_geometry: dict[str, Any],
        *,
        left_position: Sequence[float] = (0.0, 0.0, 0.0),
        left_rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        left_scale: Sequence[float] = (1.0, 1.0, 1.0),
        right_position: Sequence[float] = (0.0, 0.0, 0.0),
        right_rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        right_scale: Sequence[float] = (1.0, 1.0, 1.0),
        **kwargs: Any,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "csg",
                "op": op,
                "left": {
                    "geometry": left_geometry,
                    "transform": {
                        "position": [float(v) for v in left_position],
                        "rotation_deg": [float(v) for v in left_rotation_deg],
                        "scale": [float(v) for v in left_scale],
                    },
                },
                "right": {
                    "geometry": right_geometry,
                    "transform": {
                        "position": [float(v) for v in right_position],
                        "rotation_deg": [float(v) for v in right_rotation_deg],
                        "scale": [float(v) for v in right_scale],
                    },
                },
            },
            **kwargs,
        )

    def add_box(
        self,
        object_id: str,
        *,
        size: Sequence[float] = (1.0, 1.0, 1.0),
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "box", "size": [float(v) for v in size]},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            forward_axis=forward_axis,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_sphere(
        self,
        object_id: str,
        *,
        radius: float = 0.5,
        segments: int = 32,
        rings: int = 16,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "sphere", "radius": float(radius), "segments": int(segments), "rings": int(rings)},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            forward_axis=forward_axis,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_cylinder(
        self,
        object_id: str,
        *,
        radius_top: float = 0.5,
        radius_bottom: float = 0.5,
        height: float = 1.0,
        segments: int = 32,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "cylinder",
                "radius_top": float(radius_top),
                "radius_bottom": float(radius_bottom),
                "height": float(height),
                "segments": int(segments),
            },
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            forward_axis=forward_axis,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_plane(
        self,
        object_id: str,
        *,
        width: float = 10.0,
        depth: float = 10.0,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        visible: bool = True,
        is_static_support: bool = True,
        is_shadow_catcher: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "plane", "width": float(width), "depth": float(depth)},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            visible=visible,
            is_static_support=is_static_support,
            is_shadow_catcher=is_shadow_catcher,
        )

    def add_cone(
        self,
        object_id: str,
        *,
        radius: float = 0.5,
        height: float = 1.0,
        segments: int = 32,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "cone", "radius": float(radius), "height": float(height), "segments": int(segments)},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_torus(
        self,
        object_id: str,
        *,
        major_radius: float = 0.75,
        minor_radius: float = 0.25,
        major_segments: int = 32,
        minor_segments: int = 16,
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {
                "type": "torus",
                "major_radius": float(major_radius),
                "minor_radius": float(minor_radius),
                "major_segments": int(major_segments),
                "minor_segments": int(minor_segments),
            },
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_gltf(
        self,
        object_id: str,
        path: str | Path,
        *,
        node: str | None = None,
        up_axis: UpAxis = "y_up",
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        animation_clip: str | None = None,
        animation_time_s: float | None = None,
        morph_weights: Sequence[float] | None = None,
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "gltf", "path": str(Path(path)), "node": node, "up_axis": up_axis},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            forward_axis=forward_axis,
            animation_clip=animation_clip,
            animation_time_s=animation_time_s,
            morph_weights=morph_weights,
            visible=visible,
            is_static_support=is_static_support,
        )

    def add_obj(
        self,
        object_id: str,
        path: str | Path,
        *,
        up_axis: UpAxis = "y_up",
        material: str | None = None,
        position: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
        scale: Sequence[float] = (1.0, 1.0, 1.0),
        forward_axis: Sequence[float] = (0.0, 0.0, 1.0),
        visible: bool = True,
        is_static_support: bool = False,
    ) -> Scene:
        return self._add_object(
            object_id,
            {"type": "obj", "path": str(Path(path)), "up_axis": up_axis},
            material=material,
            position=position,
            rotation_deg=rotation_deg,
            scale=scale,
            forward_axis=forward_axis,
            visible=visible,
            is_static_support=is_static_support,
        )

    def place_on(
        self,
        object_id: str,
        target_id: str,
        *,
        offset_y: float = 0.0,
        align_xz: bool = False,
    ) -> Scene:
        self.constraints.append(
            {
                "type": "place_on",
                "object_id": object_id,
                "target_id": target_id,
                "offset_y": float(offset_y),
                "align_xz": bool(align_xz),
            }
        )
        return self

    def align_to(
        self,
        object_id: str,
        target_id: str,
        *,
        axis: AlignAxis,
        anchor: AlignAnchor = "center",
    ) -> Scene:
        self.constraints.append(
            {
                "type": "align_to",
                "object_id": object_id,
                "target_id": target_id,
                "axis": axis,
                "anchor": anchor,
            }
        )
        return self

    def face_toward(
        self,
        object_id: str,
        *,
        target_id: str | None = None,
        point: Sequence[float] | None = None,
    ) -> Scene:
        self.constraints.append(
            {
                "type": "face_toward",
                "object_id": object_id,
                "target_id": target_id,
                "point": [float(v) for v in point] if point is not None else None,
            }
        )
        return self

    def set_timeline(self, *, fps: float = 24.0, duration_s: float = 0.0) -> Scene:
        self.timeline = {"fps": float(fps), "duration_s": float(duration_s)}
        return self

    @staticmethod
    def _normalize_easing(easing: EasingName | dict[str, Any]) -> dict[str, Any]:
        if isinstance(easing, dict):
            return dict(easing)
        return {"type": str(easing)}

    @classmethod
    def _normalize_keyframes(
        cls,
        keyframes: Sequence[Any],
        convert_val: Any,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for kf in keyframes:
            if isinstance(kf, dict):
                out.append(
                    {
                        "time_s": float(kf["time_s"]),
                        "value": convert_val(kf["value"]),
                        "easing": cls._normalize_easing(kf.get("easing", "linear")),
                    }
                )
            elif len(kf) == 2:
                out.append(
                    {
                        "time_s": float(kf[0]),
                        "value": convert_val(kf[1]),
                        "easing": {"type": "linear"},
                    }
                )
            else:
                out.append(
                    {
                        "time_s": float(kf[0]),
                        "value": convert_val(kf[1]),
                        "easing": cls._normalize_easing(kf[2]),
                    }
                )
        return out

    def animate_object_position(self, object_id: str, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "object_position",
                "object_id": object_id,
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_object_rotation(self, object_id: str, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "object_rotation_deg",
                "object_id": object_id,
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_object_scale(self, object_id: str, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "object_scale",
                "object_id": object_id,
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_morph_weight(self, object_id: str, target_index: int, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "object_morph_weight",
                "object_id": object_id,
                "target_index": int(target_index),
                "keyframes": self._normalize_keyframes(keyframes, float),
            }
        )
        return self

    def animate_material_color(self, material_id: str, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "material_base_color",
                "material_id": material_id,
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_material_roughness(self, material_id: str, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "material_roughness",
                "material_id": material_id,
                "keyframes": self._normalize_keyframes(keyframes, float),
            }
        )
        return self

    def animate_light_intensity(self, light_index: int, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "light_intensity",
                "light_index": int(light_index),
                "keyframes": self._normalize_keyframes(keyframes, float),
            }
        )
        return self

    def animate_camera_position(self, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "camera_position",
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_camera_target(self, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "camera_target",
                "keyframes": self._normalize_keyframes(keyframes, lambda v: [float(x) for x in v]),
            }
        )
        return self

    def animate_camera_focal_length(self, keyframes: Sequence[Any]) -> Scene:
        self.animations.append(
            {
                "type": "camera_focal_length",
                "keyframes": self._normalize_keyframes(keyframes, float),
            }
        )
        return self

    def animate_camera_orbit(
        self,
        *,
        target: Sequence[float] = (0.0, 0.5, 0.0),
        radius: float = 4.0,
        elevation_deg: float = 20.0,
        start_azimuth_deg: float = 0.0,
        end_azimuth_deg: float = 360.0,
        start_time_s: float = 0.0,
        end_time_s: float = 2.0,
        easing: EasingName | dict[str, Any] = "linear",
    ) -> Scene:
        self.animations.append(
            {
                "type": "camera_orbit",
                "target": [float(v) for v in target],
                "radius": float(radius),
                "elevation_deg": float(elevation_deg),
                "start_azimuth_deg": float(start_azimuth_deg),
                "end_azimuth_deg": float(end_azimuth_deg),
                "start_time_s": float(start_time_s),
                "end_time_s": float(end_time_s),
                "easing": self._normalize_easing(easing),
            }
        )
        return self

    def animate_camera_spline(
        self,
        points: Sequence[Sequence[float]],
        *,
        start_time_s: float = 0.0,
        end_time_s: float = 2.0,
        closed: bool = False,
        easing: EasingName | dict[str, Any] = "linear",
    ) -> Scene:
        self.animations.append(
            {
                "type": "camera_spline",
                "points": [[float(p[0]), float(p[1]), float(p[2])] for p in points],
                "start_time_s": float(start_time_s),
                "end_time_s": float(end_time_s),
                "closed": bool(closed),
                "easing": self._normalize_easing(easing),
            }
        )
        return self

    def to_ir(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "width": self.width,
            "height": self.height,
            "environment": self.environment,
            "camera": self.camera,
            "lights": self.lights,
            "materials": self.materials,
            "objects": self.objects,
            "constraints": self.constraints,
            "timeline": self.timeline,
            "animations": self.animations,
        }

    def validate(self, *, session: PrismxSession | None = None) -> ValidateResult:
        return _invoke_engine({"op": "validate", "scene": self.to_ir()}, session=session)  # type: ignore[return-value]

    def inspect_spatial(self, *, session: PrismxSession | None = None) -> SpatialReport:
        return _invoke_engine({"op": "inspect_spatial", "scene": self.to_ir()}, session=session)  # type: ignore[return-value]

    def inspect_framing(
        self,
        *,
        ray_grid_width: int = 160,
        ray_grid_height: int = 90,
        session: PrismxSession | None = None,
    ) -> FramingReport:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "inspect_framing",
                "scene": self.to_ir(),
                "ray_grid_width": int(ray_grid_width),
                "ray_grid_height": int(ray_grid_height),
            },
            session=session,
        )

    def inspect_lighting(
        self,
        *,
        samples: int = 4,
        width: int = 160,
        height: int = 90,
        backend: RenderBackend = "auto",
        session: PrismxSession | None = None,
    ) -> LightingReport:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "inspect_lighting",
                "scene": self.to_ir(),
                "samples": int(samples),
                "width": int(width),
                "height": int(height),
                "backend": backend,
            },
            session=session,
        )

    def settle(
        self,
        *,
        duration_s: float = 2.5,
        substeps_per_sec: int = 120,
        gravity: Sequence[float] = (0.0, -9.81, 0.0),
        apply: bool = True,
        session: PrismxSession | None = None,
    ) -> SettleReport:
        report: SettleReport = _invoke_engine(  # type: ignore[assignment]
            {
                "op": "settle_physics",
                "scene": self.to_ir(),
                "duration_s": float(duration_s),
                "substeps_per_sec": int(substeps_per_sec),
                "gravity": [float(v) for v in gravity],
            },
            session=session,
        )
        if apply:
            poses = {o["id"]: o for o in report["objects"]}
            for obj in self.objects:
                if obj["id"] in poses:
                    obj["transform"]["position"] = list(poses[obj["id"]]["position"])
                    obj["transform"]["rotation_deg"] = list(poses[obj["id"]]["rotation_deg"])
        return report

    def bake_physics(
        self,
        *,
        duration_s: float = 2.5,
        fps: float = 24.0,
        substeps_per_sec: int = 120,
        gravity: Sequence[float] = (0.0, -9.81, 0.0),
        apply: bool = True,
        session: PrismxSession | None = None,
    ) -> BakePhysicsReport:
        report: BakePhysicsReport = _invoke_engine(  # type: ignore[assignment]
            {
                "op": "bake_physics",
                "scene": self.to_ir(),
                "duration_s": float(duration_s),
                "fps": float(fps),
                "substeps_per_sec": int(substeps_per_sec),
                "gravity": [float(v) for v in gravity],
            },
            session=session,
        )
        if apply:
            self.animations.extend(report["tracks"])
            self.timeline["fps"] = float(fps)
            self.timeline["duration_s"] = max(float(self.timeline.get("duration_s", 0.0)), float(duration_s))
        return report

    def inspect_timeline(
        self,
        *,
        start_frame: int = 0,
        end_frame: int | None = None,
        fps: float | None = None,
        frame_step: int = 1,
        ray_grid_width: int = 128,
        ray_grid_height: int = 72,
        session: PrismxSession | None = None,
    ) -> TimelineReport:
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "inspect_timeline",
                "scene": self.to_ir(),
                "start_frame": int(start_frame),
                "end_frame": int(end_frame) if end_frame is not None else None,
                "fps": float(fps) if fps is not None else None,
                "frame_step": int(frame_step),
                "ray_grid_width": int(ray_grid_width),
                "ray_grid_height": int(ray_grid_height),
            },
            session=session,
        )

    def render_still(
        self,
        output_path: str | Path,
        *,
        engine: RenderEngine = "raster",
        backend: RenderBackend = "auto",
        samples: int = 32,
        max_bounces: int = 6,
        seed: int = 0,
        indirect_clamp: float = 10.0,
        tone_mapper: ToneMapper = "agx",
        denoise: bool = False,
        denoise_iterations: int = 3,
        time_s: float | None = None,
        frame: int | None = None,
        motion_blur_subframes: int = 1,
        output_format: OutputFormat | None = None,
        aovs: Sequence[AovPass] = (),
        aov_dir: str | Path | None = None,
        write_manifest: bool = False,
        depth_max_m: float | None = None,
        session: PrismxSession | None = None,
    ) -> RenderStillResult:
        out = Path(output_path)
        fmt: OutputFormat
        if output_format is not None:
            fmt = output_format
        elif out.suffix.lower() == ".exr":
            fmt = "exr"
        else:
            fmt = "png"
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "render_still",
                "scene": self.to_ir(),
                "options": {
                    "engine": engine,
                    "backend": backend,
                    "samples": int(samples),
                    "max_bounces": int(max_bounces),
                    "seed": int(seed),
                    "indirect_clamp": float(indirect_clamp),
                    "tone_mapper": tone_mapper,
                    "denoise": bool(denoise),
                    "denoise_iterations": int(denoise_iterations),
                    "time_s": float(time_s) if time_s is not None else None,
                    "frame": int(frame) if frame is not None else None,
                    "motion_blur_subframes": int(motion_blur_subframes),
                    "format": fmt,
                    "aovs": list(aovs),
                    "aov_dir": str(Path(aov_dir)) if aov_dir is not None else None,
                    "write_manifest": bool(write_manifest),
                    "depth_max_m": float(depth_max_m) if depth_max_m is not None else None,
                    "output_path": str(out),
                },
            },
            session=session,
        )

    def render_video(
        self,
        output_path: str | Path,
        *,
        format: VideoFormat | None = None,
        engine: RenderEngine = "raster",
        backend: RenderBackend = "auto",
        samples: int = 16,
        max_bounces: int = 4,
        seed: int = 0,
        indirect_clamp: float = 10.0,
        tone_mapper: ToneMapper = "agx",
        denoise: bool = False,
        denoise_iterations: int = 3,
        motion_blur_subframes: int = 1,
        start_frame: int = 0,
        end_frame: int | None = None,
        fps: float | None = None,
        bitrate_kbps: int = 4000,
        aovs: Sequence[AovPass] = (),
        aov_format: OutputFormat = "png",
        aov_dir: str | Path | None = None,
        write_manifest: bool = False,
        depth_max_m: float | None = None,
        ffmpeg_path: str | Path | None = None,
        session: PrismxSession | None = None,
    ) -> RenderVideoResult:
        out = Path(output_path)
        vid_fmt: VideoFormat
        if format is not None:
            vid_fmt = format
        elif out.suffix.lower() == ".webm":
            vid_fmt = "webm"
        else:
            vid_fmt = "mp4"
        return _invoke_engine(  # type: ignore[return-value]
            {
                "op": "render_video",
                "scene": self.to_ir(),
                "options": {
                    "engine": engine,
                    "backend": backend,
                    "samples": int(samples),
                    "max_bounces": int(max_bounces),
                    "seed": int(seed),
                    "indirect_clamp": float(indirect_clamp),
                    "tone_mapper": tone_mapper,
                    "denoise": bool(denoise),
                    "denoise_iterations": int(denoise_iterations),
                    "motion_blur_subframes": int(motion_blur_subframes),
                    "format": vid_fmt,
                    "output_path": str(out),
                    "start_frame": int(start_frame),
                    "end_frame": int(end_frame) if end_frame is not None else None,
                    "fps": float(fps) if fps is not None else None,
                    "bitrate_kbps": int(bitrate_kbps),
                    "aovs": list(aovs),
                    "aov_format": aov_format,
                    "aov_dir": str(Path(aov_dir)) if aov_dir is not None else None,
                    "write_manifest": bool(write_manifest),
                    "depth_max_m": float(depth_max_m) if depth_max_m is not None else None,
                    "ffmpeg_path": str(ffmpeg_path) if ffmpeg_path is not None else None,
                },
            },
            session=session,
        )

    def preview(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        engine: RenderEngine = "raster",
        backend: RenderBackend = "auto",
        session: PrismxSession | None = None,
    ) -> PreviewHandle:
        owns = session is None
        sess = session if session is not None else PrismxSession()
        try:
            info = _invoke_engine(
                {
                    "op": "start_preview",
                    "scene": self.to_ir(),
                    "host": str(host),
                    "port": int(port),
                    "engine": engine,
                    "backend": backend,
                },
                session=sess,
            )
            return PreviewHandle(
                url=str(info["url"]),
                host=str(info["host"]),
                port=int(info["port"]),
                session=sess,
                owns_session=owns,
            )
        except Exception:
            if owns:
                sess.close()
            raise
