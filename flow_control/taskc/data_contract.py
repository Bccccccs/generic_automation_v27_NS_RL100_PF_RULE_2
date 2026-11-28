"""C1 预接入：只读取有完成声明和文件哈希的冻结导出，不修改旧 B53。

不把分段 dt 行直接投入固定步长 ARX；返回原生时间序列供后续分段重采样。
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .metrics import FORCES, JETS, finite_array
from .environment import Reference


def validate_registry(records):
    seen, ids = {}, set()
    if not records:
        raise ValueError("家族登记不能为空")
    for r in records:
        required = ("id", "split", "origin_id", "snapshot_sha256", "template_sha256", "reference_id")
        if any(not r.get(k) or r[k] in ("未分配", "未核验") for k in required):
            raise ValueError("缺少真实母轨迹/快照/参考绑定")
        if r["split"] not in ("train", "development", "sealed") or r["id"] in ids:
            raise ValueError("split 无效或重复 ID")
        ids.add(r["id"])
        for key in ("origin_id", "snapshot_sha256"):
            identity = (key, r[key])
            if identity in seen and seen[identity] != r["split"]:
                raise ValueError("关联母轨迹或快照跨评估边界泄漏")
            seen[identity] = r["split"]


def _read_frozen(entry, root):
    if entry.get("complete") is not True or entry.get("quality_passed") is not True:
        raise ValueError("拒绝读取未完成/未质检文件")
    p = Path(entry["path"])
    p = p if p.is_absolute() else root / p
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
        raise ValueError("冻结文件哈希不匹配")
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    columns = ("physical_time",) + FORCES + tuple(f"actual_massflow_{i:02d}" for i in range(1, 25))
    if not rows or any(k not in rows[0] for k in columns):
        raise ValueError("缺少时间/六区力/24路实际流量；不能用命令流量代替")
    values = finite_array([[float(row[k]) for k in columns] for row in rows])
    if len(values) < 2 or np.any(np.diff(values[:, 0]) <= 0):
        raise ValueError("时间重复或倒退")
    return values


def load_pair(manifest_path, *, allow_sealed=False):
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    validate_registry(manifest["registry"])
    case, reference = manifest["case"], manifest["reference"]
    binding = next((r for r in manifest["registry"] if r["id"] == case["id"]), None)
    if binding is None or binding["reference_id"] != reference["id"]:
        raise ValueError("参考未绑定")
    if binding["split"] == "sealed" and not allow_sealed:
        raise ValueError("封存数据仅允许冻结后的最终计分读取")
    for key in ("template_sha256", "snapshot_sha256", "origin_id"):
        if case.get(key) != reference.get(key) or case.get(key) != binding[key]:
            raise ValueError(f"参考配对不一致: {key}")
    y, ref = _read_frozen(case, path.parent), _read_frozen(reference, path.parent)
    if np.any(np.abs(ref[:, 7:]) > 1e-10):
        raise ValueError("参考不是无喷气")
    actual = y[:, 7:]
    if np.any(actual < 0) or np.any(actual[:, [i-1 for i in range(1, 25) if i not in JETS]] > 1e-10):
        raise ValueError("吸气或非代表喷口动作")
    trajectory = Reference(ref[:, 0], ref[:, 1:7], max_gap_s=reference["max_gap_s"])
    paired = np.array([trajectory.at(t) for t in y[:, 0]])
    return {"time": y[:, 0], "actual": actual[:, [j-1 for j in JETS]],
            "absolute": y[:, 1:7], "reference": paired, "delta": y[:, 1:7] - paired,
            "binding": binding, "native_dt": np.diff(y[:, 0]),
            "resampling_required_before_fixed_dt_arx": True}
