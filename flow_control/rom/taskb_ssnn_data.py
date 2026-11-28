"""Task B 固定初态、动作区间与力报告的时间合同。"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flow_control import taskb_ssnn_data as released_data
from starccm.control.control_spec import LOAD_COLUMNS as FORCES

JETS = (2, 3, 9, 11, 17, 19)
COMMANDS = tuple(f"cmd_massflow_{j:02d}" for j in JETS)
OTHER_COMMANDS = tuple(f"cmd_massflow_{j:02d}" for j in range(1, 25) if j not in JETS)
ACTUAL = tuple(f"actual_massflow_{j:02d}" for j in JETS)
DELTAS = tuple(f"delta_{force}" for force in FORCES)
START = 0.6
DT = 0.001
SOLVER_DT = 0.0001
STRIDE = 10
TIME_ATOL = 1e-8
MODEL_SPLITS = {"train": "train", "development": "dev"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, columns: tuple[str, ...], values: np.ndarray) -> None:
    np.savetxt(path, values, delimiter=",", header=",".join(columns), comments="", fmt="%.17g")


def read_csv(path: Path, columns: tuple[str, ...], *, require_zero: tuple[str, ...] = ()) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(columns).issubset(names):
            raise ValueError(f"{path}: 缺列或存在重复列，要求 {columns}")
        optional = tuple(name for name in require_zero if name in names)
        values = np.array([[float(row[name]) for name in (*columns, *optional)] for row in reader])
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{path}: 数据为空或包含非有限值")
    if np.any(values[:, len(columns):] != 0):
        raise ValueError(f"{path}: 六路之外的喷口指令必须为零")
    return values[:, :len(columns)]


def model_times(n: int, dt: float = DT) -> np.ndarray:
    return START + dt * np.arange(1, n + 1)


def read_commands(path: Path, dt: float = DT) -> np.ndarray:
    """原生时间区间，或同列名的 1 ms 区间。"""
    values = read_csv(path, ("t_start", "t_end", *COMMANDS), require_zero=OTHER_COMMANDS)
    n = len(values)
    for source_dt in (SOLVER_DT, DT):
        ticks = START + source_dt * np.arange(n + 1)
        if not np.allclose(values[:, :2], np.column_stack((ticks[:-1], ticks[1:])), rtol=0, atol=TIME_ATOL):
            continue
        commands = values[:, 2:]
        if source_dt == dt:
            return commands.copy()
        if source_dt > dt:
            return np.repeat(commands, STRIDE, axis=0)
        if n % STRIDE == 0:
            bins = commands.reshape(-1, STRIDE, 6)
            if np.all(bins == bins[:, :1, :]):
                return bins[:, 0, :].copy()
        raise ValueError(f"{path}: 动作时间或切换未与模型时间网格对齐")
    raise ValueError(f"{path}: 动作表须从 0.6 s 以连续的 0.1 ms 或 1 ms 区间开始")


def read_reference(path: Path, dt: float = DT) -> np.ndarray:
    values = read_csv(path, ("physical_time", *FORCES))
    if np.isclose(values[0, 0], START, rtol=0, atol=TIME_ATOL):
        values = values[1:]
    for source_dt in (dt, SOLVER_DT) if dt == DT else (dt,):
        if len(values) and np.allclose(values[:, 0], model_times(len(values), source_dt), rtol=0, atol=TIME_ATOL):
            stride = round(dt / source_dt)
            reference = values[stride - 1 :: stride, 1:].copy()
            if len(reference):
                return reference
    raise ValueError(f"{path}: 全关参考时间网格不连续或起点不符")


@dataclass
class Case:
    case_id: str
    split: str
    kind: str
    commands: np.ndarray
    actual: np.ndarray
    delta: np.ndarray
    mask: np.ndarray
    family_id: str = ""


def read_case(entry: dict, schedule: Path, reports: Path, reference: np.ndarray, dt: float) -> Case:
    commands = read_commands(schedule, dt)
    times = model_times(len(commands), dt)
    values = read_csv(reports, ("physical_time", *ACTUAL, *FORCES))
    if np.isclose(values[0, 0], START, rtol=0, atol=TIME_ATOL):
        values = values[1:]
    if len(values) != len(times) or not np.allclose(values[:, 0], times, rtol=0, atol=TIME_ATOL):
        raise ValueError(f"{reports}: 力与流量的时间行必须与动作表完整对齐")
    if len(reference) < len(times):
        raise ValueError(f"{reports}: 全关参考时长不足")
    samples = values
    active = np.any(commands != 0.0, axis=0).sum()
    if entry["kind"] == "single" and active != 1:
        raise ValueError(f"{schedule}: 单口工况必须恰有一个活动喷口")
    if entry["kind"] == "double" and np.max(np.count_nonzero(commands, axis=1)) != 2:
        raise ValueError(f"{schedule}: 双口工况须包含恰好两口同时动作")
    return Case(entry["case_id"], entry["split"], entry["kind"], commands,
                samples[:, 1:7].copy(), samples[:, 7:] - reference[:len(times)], np.ones(len(times), dtype=bool))


def load_synthetic_dataset(manifest: Path, dt: float) -> tuple[list[Case], Path, dict]:
    payload = json.loads(manifest.read_text())
    expected_status = "SYNTHETIC"
    if payload.get("schema") != "taskB_ssnn_model_data_v1" or payload.get("status") != expected_status:
        raise ValueError(f"{manifest}: 缺少要求的数据合同与放行状态 {expected_status}")
    entries = payload["cases"]
    ids = [entry["case_id"] for entry in entries]
    if (len(set(ids)) != len(ids) or {entry["split"] for entry in entries} != {"train", "dev"}
            or any(entry["kind"] not in {"single", "double", "switch", "off"} for entry in entries)):
        raise ValueError("工况必须唯一，清单只含已放行的 train/dev 及受支持的动作类别")

    fingerprints = {"manifest": {"path": str(manifest.resolve()), "sha256": sha256(manifest)}, "inputs": {}}
    report_paths = set()

    def source(spec: dict) -> Path:
        path = (manifest.parent / spec["path"]).resolve()
        digest = sha256(path)
        if digest != spec["sha256"]:
            raise ValueError(f"{path}: 数据文件与放行指纹不一致")
        fingerprints["inputs"][str(path)] = digest
        return path

    ref_path = source(payload["reference"])
    reference = read_reference(ref_path, dt)
    cases = []
    for entry in entries:
        schedule = source(entry["schedule"])
        reports = source(entry["reports"])
        if reports == ref_path or reports in report_paths:
            raise ValueError(f"{reports}: 重复用作工况报告或全关参考")
        report_paths.add(reports)
        cases.append(read_case(entry, schedule, reports, reference, dt))
    return cases, ref_path, fingerprints



def load_released_dataset(
    directory: Path, dt: float, *, provisional: bool = False,
) -> tuple[list[Case], np.ndarray, dict]:
    """只使用 A 明确放行且已哈希校验的训练和开发轨迹。"""
    contract_path = directory / "data_contract.json"
    manifest_path = directory / "dataset_manifest.csv"
    contract_bytes = contract_path.read_bytes()
    contract = json.loads(contract_bytes)
    expected_status = "provisional_development" if provisional else "released"
    if contract.get("status") != expected_status:
        detail = "复现入口要求临时开发数据" if provisional else "A 尚未正式放行数据"
        raise ValueError(f"{directory}: {detail}")
    if (tuple(contract["input_columns"]) != tuple(f"J{j:02d}" for j in JETS)
            or tuple(contract["output_columns"]) != FORCES or contract["initial_time_s"] != START):
        raise ValueError(f"{directory}: 六喷口或六区报告合同不符")
    split_path = directory / released_data.SPLIT_MANIFEST
    manifest_sha = sha256(manifest_path)
    if provisional and contract["schema_version"] == released_data.LEGACY_SCHEMA:
        # trial06 的旧合同没有发布划分哈希，仅临时复现保留此兼容路径。
        split_sha = sha256(split_path)
        with manifest_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        split_sha = contract.get("split_manifest_sha256")
        if not split_sha:
            raise ValueError("数据合同缺少 A 发布的 split_manifest_sha256")
        rows = released_data.validate_split_manifest(directory)
    inputs = {str(contract_path): hashlib.sha256(contract_bytes).hexdigest(), str(manifest_path): manifest_sha,
              str(split_path): split_sha}
    path_key = "npz_native" if dt == SOLVER_DT else "npz_1ms"
    reference_path = directory / "reference_fz.csv"
    reference_times, reference = released_data.load_reference(directory, dt_s=dt)
    if (not len(reference) or reference.shape != (len(reference_times), 6)
            or not np.isfinite(reference).all()
            or not np.allclose(reference_times, model_times(len(reference_times), dt), rtol=0, atol=TIME_ATOL)):
        raise ValueError("放行的全关参考网格或数据不符")
    inputs[str(reference_path)] = contract["reference_sha256"]
    cases = []
    expected_case_status = "provisional_development_only" if provisional else "released"
    for split, model_split in MODEL_SPLITS.items():
        by_id = {row["case_id"]: row for row in rows if row["split"] == split
                 and row["scientific_status"] == expected_case_status}
        released = list(released_data.load_cases(directory, split, dt_s=dt, allow_provisional=provisional))
        if not by_id:
            raise ValueError(f"放行清单缺少 {split} 数据")
        if [sample["case_id"] for sample in released] != list(by_id):
            raise ValueError(f"{split} 已放行工况与实际加载工况不一致")
        for sample in released:
            case_id = sample["case_id"]
            row = by_id[case_id]
            if sample["family_id"] != row["family_id"]:
                raise ValueError(f"{case_id}: 加载轨迹的家族与已校验划分不一致")
            end = sample["t_end_s"]
            n = len(end)
            signals = [sample[name] for name in ("u_cmd_kg_s", "u_actual_kg_s", "fz_n", "reference_fz_n", "delta_fz_n")]
            if (not n or end.shape != (n,) or sample["t_start_s"].shape != (n,)
                    or not np.allclose(end, model_times(n, dt), rtol=0, atol=TIME_ATOL)
                    or not np.allclose(sample["t_start_s"], model_times(n, dt) - dt, rtol=0, atol=TIME_ATOL)
                    or any(x.shape != (n, 6) or not np.isfinite(x).all() for x in signals)):
                raise ValueError(f"{case_id}: 数据形状、时间行或数值不符")
            u, actual, force, ref, delta = signals
            mask = sample["loss_mask"]
            if (mask.dtype != np.dtype(bool) or mask.shape != (n,)
                    or not np.array_equal(delta, force - ref)):
                raise ValueError(f"{case_id}: 数据掩码或同刻参考差分不符")
            cases.append(Case(case_id, model_split, {"pair": "double"}.get(row["kind"], row["kind"]),
                              u, actual, delta, mask, row["family_id"]))
            if not np.array_equal(ref, reference[:n]):
                raise ValueError(f"{case_id}: 轨迹参考与放行全关参考不一致")
            inputs[str((directory / row[path_key]).resolve())] = row[path_key + "_sha256"]
    end_required = max(float(row["planned_end_s"]) for row in rows
                       if row["split"] in {"train", "development", "sealed"})
    if model_times(len(reference), dt)[-1] < end_required - TIME_ATOL:
        raise ValueError("放行轨迹导出的全关参考未覆盖全部计划工况")
    if any(sha256(path) != inputs[str(path)] for path in (contract_path, manifest_path, split_path)):
        raise ValueError("加载期间数据合同或划分清单发生变化")
    return cases, reference, {
        "contract": contract, "inputs": inputs, "reference_source": str(reference_path),
        "dataset_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "split_manifest": {"path": str(split_path), "sha256": split_sha},
    }
