"""Measured geometry of the actuator mouths and the six force integration regions."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import yaml

from flow_control.rom.taskb_ssnn_data import FORCES, sha256


def _surface_name(full_name: str) -> str:
    return re.split(r"[:.]\s*", full_name)[-1].strip()


def read_geometry(inspection: Path, mapping: Path) -> tuple[np.ndarray, dict]:
    data = yaml.safe_load(inspection.read_text())
    region, = [r for r in data["regions"] if r["name"] == "区域"]
    surfaces = {}
    names = {}
    for boundary in region["boundaries"]:
        full_name = boundary["name"]
        name = _surface_name(full_name)
        if not re.fullmatch(r"J(?:ET)?(?:0[1-9]|1[0-9]|2[0-4])", name):
            continue
        if name in surfaces:
            raise ValueError(f"喷口或载荷面短名不唯一 {name}")
        surfaces[name] = boundary
        names[name] = full_name
    if set(surfaces) != {f"{prefix}{j:02}" for j in range(1, 25) for prefix in ("J", "JET")}:
        raise ValueError("缺少 24 口或 24 个载荷积分面")
    mouths = [surfaces[f"J{j:02}"] for j in range(1, 25)]
    xyz = np.asarray([b["centroid_m"] for b in mouths], dtype=float)
    area = np.asarray([b["area_m2"] for b in mouths], dtype=float)
    normal = np.asarray([b["mean_face_normal"] for b in mouths], dtype=float)
    with mapping.open() as stream:
        rows = {r["unified_column_name"]: r for r in csv.DictReader(stream)}
    reports = {r["name"]: r for r in data["reports"]}
    centers = []
    zone = np.full(24, -1)
    for z, force in enumerate(FORCES):
        parts = rows[force]["integrated_surfaces"].split(",")
        report = reports[force.removeprefix("Fz_")]
        direction = [float(x) for x in report["getDirection"].split("]")[0].strip("[").split(",")]
        if (len(parts) != 4 or set(parts) != {_surface_name(p) for p in report["parts"]}
                or direction != [0., 0., 1.]):
            raise ValueError(f"{force} 积分面或方向与模板不符")
        for p in parts:
            i = int(p.removeprefix("JET")) - 1
            if zone[i] >= 0:
                raise ValueError(f"重复积分面 {p}")
            zone[i] = z
        patch_area = np.asarray([surfaces[p]["area_m2"] for p in parts], dtype=float)
        if not np.all(patch_area > 0):
            raise ValueError(f"{force} 的载荷面积无效")
        centers.append(np.average([surfaces[p]["centroid_m"] for p in parts], axis=0, weights=patch_area))
    centers = np.asarray(centers)
    lengths = np.linalg.norm(normal, axis=1)
    if (not np.isfinite(np.r_[xyz.ravel(), centers.ravel(), area, normal.ravel()]).all()
            or not np.all(area > 0) or not np.all((lengths > .1) & (lengths < 1.0001))
            or np.min(zone) < 0 or len(np.unique(xyz, axis=0)) != 24):
        raise ValueError("几何测量无效")
    along = centers[-2:].mean(axis=0) - centers[:2].mean(axis=0)
    along /= np.linalg.norm(along)
    across = (centers[1::2] - centers[::2]).mean(axis=0)
    across -= along * (across @ along)
    across /= np.linalg.norm(across)
    frame = np.column_stack((along, across, np.cross(along, across)))
    scale = np.maximum(np.ptp((centers - centers.mean(axis=0)) @ frame, axis=0), np.sqrt(np.median(area)))
    coords = (xyz - centers.mean(axis=0)) @ frame / scale
    relative = (xyz - centers[zone]) @ frame / scale
    features = np.column_stack([coords, relative, np.log(area / np.median(area)), normal @ frame])
    if not np.isfinite(features).all():
        raise ValueError("无法从六区确定车体坐标系")
    return features, dict(centroids_m=xyz.tolist(), areas_m2=area.tolist(), mean_face_normals_body=(normal @ frame).tolist(),
                          zone_centroids_m=centers.tolist(), region_index=zone.tolist(), frame=frame.tolist(),
                          scales_m=scale.tolist(), surface_names=names, inspection_sha256=sha256(inspection),
                          mapping_sha256=sha256(mapping))
