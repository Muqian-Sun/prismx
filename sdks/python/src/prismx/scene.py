"""Declarative 3D Scene builder and inspection/render entry points for prismx."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from ._runtime import PrismxSession, _invoke_engine
from .types import (
    AlignAnchor,
    AlignAxis,
    AssetInspectReport,
    FramingReport,
    HostProbeReport,
    LightingReport,
    OutputFormat,
    ProceduralTextureSpec,
    RenderBackend,
    RenderEngine,
    RenderStillResult,
    SpatialReport,
    ToneMapper,
    UpAxis,
    ValidateResult,
)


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

    def set_camera(
        self,
        *,
        position: Sequence[float],
        target: Sequence[float],
        up: Sequence[float] = (0.0, 1.0, 0.0),
        fov_y_deg: float = 45.0,
        near: float = 0.05,
        far: float = 500.0,
    ) -> Scene:
        self.camera = {
            "position": [float(v) for v in position],
            "target": [float(v) for v in target],
            "up": [float(v) for v in up],
            "fov_y_deg": float(fov_y_deg),
            "near": float(near),
            "far": float(far),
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
            }
        )
        return self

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
        output_format: OutputFormat | None = None,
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
                    "format": fmt,
                    "output_path": str(out),
                },
            },
            session=session,
        )
