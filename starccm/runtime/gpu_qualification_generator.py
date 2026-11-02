"""从已核验底稿生成当前节点的试跑配置；不替代运行时 GPU 预检。

诊断仅保存在内存，落盘仅保留结构化字段。不得借自动探测新增人工模型批准。
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from starccm.runtime.gpu_evidence import sha256_file
from starccm.runtime.gpu_preflight import (
    NVIDIA_QUERY_FIELDS,
    _allocated_gpus,
    _parse_nvidia_devices,
)
from starccm.runtime.gpu_qualification import (
    GPUQualificationError,
    load_gpu_qualification,
    parse_driver_rule,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = PROJECT_ROOT / "examples/ccm_gpu/qualification.rtxpro6000.json"
DEFAULT_EVIDENCE_ROOT = PROJECT_ROOT / "runs/_evidence"
OS_RELEASE_PATH = Path("/etc/os-release")
PROBE_TIMEOUT_SECONDS = 15
_VERSION = re.compile(
    r"Simcenter STAR-CCM\+\s+(\d+)\s+Build\s+"
    r"(\d+\.\d+\.\d+(?:-[A-Za-z0-9.]+)?)\s*"
    r"\([^\r\n)]*\b(Double|Single) Precision\)", re.IGNORECASE,
)
_DRIVER = re.compile(r"^(\d+(?:\.\d+)*)(?:-[A-Za-z0-9.]+)?$")
_MPI_VERSION = re.compile(r"^\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?$")


def _diagnose(argv: list[str], cwd: Path, *, optional: bool = False) -> str | None:
    """不在错误中拼接异常、stdout 或 stderr，防止工具输出夹带凭据。"""
    label = "STAR" if Path(argv[0]).name == "starccm+" else Path(argv[0]).name
    try:
        result = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=PROBE_TIMEOUT_SECONDS, check=False,
        )
    except FileNotFoundError:
        if optional:
            return None
        raise ValueError(f"{label} 诊断工具不存在") from None
    except subprocess.TimeoutExpired:
        raise ValueError(f"{label} 诊断超时；请在目标节点检查工具状态") from None
    except OSError:
        raise ValueError(f"{label} 诊断无法执行") from None
    if result.returncode != 0:
        raise ValueError(f"{label} 诊断失败（退出码 {result.returncode}）；原始输出未保存")
    return result.stdout or ""


def _text(value: Any, label: str) -> str:
    """只允许短的单行身份字段；不接受日志、URL 或 shell 片段。"""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._()+,/-]{0,159}", value):
        raise ValueError(f"{label} 身份字段无法可靠解析")
    return value


def _platform(cwd: Path) -> dict[str, str]:
    tokens = (_diagnose(["uname", "-srm"], cwd) or "").split()
    if len(tokens) != 3 or tokens[0] != "Linux":
        raise ValueError("仅支持可核验的 Linux 节点平台")
    try:
        release = OS_RELEASE_PATH.read_text(encoding="utf-8")
    except OSError:
        raise ValueError("无法读取 Linux /etc/os-release") from None
    ids = re.findall(r'^ID=["\']?([A-Za-z0-9._-]+)["\']?\s*$', release, re.MULTILINE)
    if len(ids) != 1:
        raise ValueError("无法唯一解析 Linux 发行版 ID")
    return {"os": "Linux", "cpu_arch": _text(tokens[2], "架构"), "os_id": ids[0]}


def _hygon_devices(cwd: Path) -> list[dict[str, Any]]:
    ids_output = _diagnose(["hy-smi", "--showuniqueid", "--json"], cwd, optional=True)
    if ids_output is None:
        return []
    try:
        ids = json.loads(ids_output)
        if not isinstance(ids, dict):
            raise ValueError
        if not ids:
            return []
        products = json.loads(_diagnose(["hy-smi", "--showproductname", "--json"], cwd) or "")
        if not isinstance(products, dict) or set(products) != set(ids):
            raise ValueError
        driver_output = _diagnose(["hy-smi", "--showdriverversion"], cwd) or ""
        driver_matches = re.findall(r"Driver Version:\s*(\S+)", driver_output)
        if len(set(driver_matches)) != 1:
            raise ValueError
        driver = driver_matches[0]
        modes_output = _diagnose(["hy-smi", "--mig"], cwd) or ""
        modes = {}
        for line in modes_output.splitlines():
            match = re.fullmatch(r"\s*(\d+)\s+.*\S\s+(\S+)\s*", line)
            if match:
                modes[int(match[1])] = match[2].lower()
        devices = []
        for key, identity in ids.items():
            match = re.fullmatch(r"card(\d+)", key)
            if match is None or not isinstance(identity, dict) or not identity.get("Unique ID"):
                raise ValueError
            product = products[key]
            name = f"{product['Card Vendor']} {product['Card Series']}"
            index = int(match[1])
            devices.append({
                "index": index, "name": _text(name, "海光设备型号"),
                "driver_version": driver, "gpu_vendor": "hygon",
                "mig_mode_current": "disabled" if modes.get(index) == "normal" else "unknown",
            })
        return sorted(devices, key=lambda device: device["index"])
    except (ValueError, KeyError, TypeError):
        raise ValueError("hy-smi 结构化设备信息无法可靠解析；原始输出未保存") from None


def _devices(cwd: Path) -> tuple[list[dict[str, Any]], str]:
    nvidia_output = _diagnose([
        "nvidia-smi", f"--query-gpu={NVIDIA_QUERY_FIELDS}", "--format=csv,noheader",
    ], cwd, optional=True)

    def parse_failure(*_args):
        return ValueError("nvidia-smi 设备信息无法可靠解析；原始输出未保存")

    nvidia = _parse_nvidia_devices(nvidia_output, parse_failure) if nvidia_output is not None else []
    hygon = _hygon_devices(cwd)
    if nvidia and hygon:
        raise ValueError("不支持混合 NVIDIA / 海光节点；请使用单一厂商环境")
    raw = nvidia or hygon
    if not raw:
        raise ValueError("未探测到 NVIDIA 或海光设备")
    devices = []
    for device in raw:
        driver = str(device["driver_version"])
        match = _DRIVER.fullmatch(driver)
        if match is None:
            raise ValueError("无法可靠解析驱动版本；原始输出未保存")
        if device["gpu_vendor"] == "nvidia" and driver != match[1]:
            raise ValueError("NVIDIA 驱动版本必须为数字点分版本")
        if str(device["mig_mode_current"]).lower() not in ("disabled", "n/a", "[n/a]", "[not supported]"):
            raise ValueError("MIG 状态未确认为禁用；请人工检查目标节点")
        name = _text(device["name"], "设备型号")
        if name.startswith("NVIDIA "):
            name = name[len("NVIDIA "):]
        devices.append({"index": device["index"], "name": name, "driver_version": driver, "gpu_vendor": device["gpu_vendor"]})
    if len({device["index"] for device in devices}) != len(devices):
        raise ValueError("设备编号重复，不能确定实际卡数")
    if len({(d["name"], d["driver_version"]) for d in devices}) != 1:
        raise ValueError("不支持不同型号或不同驱动的异构节点")
    rule = "==" + _DRIVER.fullmatch(devices[0]["driver_version"])[1]
    parse_driver_rule(rule)
    return devices, rule


def _mpi(star: Path, explicit: Path | None) -> tuple[str, Path]:
    # STAR 的 star/bin/starccm+ 与 mpi/openmpi 同属安装根；不扫描系统 MPI。
    root = star.parents[2] / "mpi/openmpi"
    candidates = []
    if root.is_dir():
        for entry in root.iterdir():
            if entry.is_dir() and _MPI_VERSION.fullmatch(entry.name):
                launchers = [
                    entry / "bin/mpirun",
                    *entry.glob("*/bin/mpirun"),
                    *entry.glob("*/*/bin/mpirun"),
                ]
                if any(path.is_file() and os.access(path, os.X_OK) for path in launchers):
                    candidates.append(entry.resolve())
    if explicit is not None:
        chosen = explicit.expanduser().resolve()
        if chosen not in candidates:
            raise ValueError("--mpi-dir 必须是该 STAR 安装 bundled OpenMPI 下含可执行 bin/mpirun 的版本目录（允许平台、平台/编译器子目录）")
    elif len(candidates) != 1:
        raise ValueError("bundled OpenMPI 版本目录缺失或不唯一；请核实安装并用 --mpi-dir 指定实际版本目录")
    else:
        chosen = candidates[0]
    return chosen.name, chosen


def _scheduler_context(scheduler: str | None, cwd: Path) -> dict[str, Any]:
    job_id = os.environ.get("SLURM_JOB_ID", "")
    selected = scheduler if scheduler is not None else "slurm" if job_id else "manual"
    if selected not in ("manual", "slurm"):
        raise ValueError("scheduler 只能是 manual 或 slurm")
    if selected == "manual":
        if job_id:
            raise ValueError("检测到 Slurm 作业上下文，不能显式改为 manual 绕过分配核对")
        return {"scheduler": "manual"}
    if not re.fullmatch(r"\d+", job_id):
        raise ValueError("Slurm 模式需要实际分配的计算节点作业上下文（SLURM_JOB_ID）")
    output = _diagnose(["scontrol", "show", "job", "-o", job_id], cwd) or ""
    fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*)=(\S*)", output))
    node_list = fields.get("NodeList", "")
    if fields.get("JobId") != job_id or fields.get("JobState") != "RUNNING" or not node_list or node_list == "(null)":
        raise ValueError("Slurm 当前作业未确认处于 RUNNING 或缺少节点分配")
    hosts = (_diagnose(["scontrol", "show", "hostnames", node_list], cwd) or "").split()
    current = socket.gethostname().split(".")[0].lower()
    if len(hosts) != 1 or hosts[0].split(".")[0].lower() != current:
        raise ValueError("Slurm 生成必须在实际分配的单节点计算环境执行")
    # 不把 ReqTRES（请求值）当成实际分配。
    allocation = {key: fields[key] for key in ("Gres", "TRES", "AllocTRES") if key in fields}
    count, _ = _allocated_gpus(allocation)
    if not count:
        raise ValueError("Slurm 作业没有可确认的 GPU/DCU 实际分配")
    return {"scheduler": "slurm", "job_id": job_id, "allocated_gpu_count": count, "single_current_node": True}


def _publish(output: Path, payload: dict[str, Any], evidence: dict[str, Any]) -> Path:
    """独占新目录，资格文件最后发布；任何异常清理本次新建的目录。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    try:
        staged = output / ".qualification.pending"
        staged.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        load_gpu_qualification(staged)
        (output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "AGENT_HANDOFF.md").write_text(
            "# 资格生成交接\n\n"
            f"- 探测时间：{evidence['generated_at']}\n"
            "- 当前阶段：试跑配置已生成，未启动 STAR 求解、未通过运行时预检。\n"
            f"- 人工核验来源：{evidence['base_path']}\n"
            f"- 底稿 SHA-256：{evidence['base_sha256']}\n"
            f"- 来源核验人 / 日期：{payload['reviewer']} / {payload['reviewed_at']}（原样继承）\n"
            "- 机器字段为自动探测事实，不代表新增人工兼容批准或 GPU 求解通过。\n"
            "- 卡数是当前节点查询到的设备数；作业分配、可见性、占用和 MPI rank 仍由原预检检查。\n"
            "- 下一步：在原 ccm 命令通过 --gpu-qualification 引用本目录 qualification.json。\n",
            encoding="utf-8",
        )
        final = output / "qualification.json"
        staged.rename(final)
        return final
    except BaseException:
        shutil.rmtree(output)
        raise


def generate_gpu_qualification(
    *, starccm_path: Path, sim_path: Path, base_path: Path,
    output_dir: Path | None = None, scheduler: str | None = None, mpi_dir: Path | None = None,
) -> Path:
    """返回新资格文件绝对路径；任何不确定的身份/人工核验匹配均拒绝生成。"""
    output = (Path(output_dir).expanduser().absolute() if output_dir is not None else
              DEFAULT_EVIDENCE_ROOT / f"qualification_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:10]}")
    if output.exists() or output.is_symlink():
        raise FileExistsError("资格生成输出目录必须是不存在的新目录")
    base_path = Path(base_path).expanduser().resolve()
    base_digest = sha256_file(base_path)
    try:
        base = load_gpu_qualification(base_path)
    except GPUQualificationError:
        raise ValueError("底稿未通过现有资格校验；请先完成该版本和模型的人工核验") from None
    if "test_only" in base:
        raise ValueError("底稿包含 test_only，不得用于生成试跑配置")
    digest = base["sim_review"].get("sim_sha256")
    if not digest:
        raise ValueError("底稿缺少 sim_review.sim_sha256，不能复用人工模型核验")
    if sha256_file(Path(sim_path).expanduser().resolve()) != digest:
        raise ValueError("实际 .sim SHA-256 与底稿不一致；必须重新人工核验模板")
    star = Path(starccm_path).expanduser().resolve()
    if not star.is_file() or not os.access(star, os.X_OK):
        raise ValueError("STAR 路径必须是本机存在且可执行的文件")
    with tempfile.TemporaryDirectory(prefix="ccm_qualify_") as temporary:
        cwd = Path(temporary).resolve()
        if cwd == PROJECT_ROOT or PROJECT_ROOT in cwd.parents:
            raise ValueError("诊断临时目录位于仓库内；请将 TMPDIR 设置为仓库之外")
        version = _diagnose([str(star), "-version"], cwd) or ""
        identities = _VERSION.findall(version)
        if len(identities) != 1:
            raise ValueError("STAR 发布号、完整 build 和精度无法唯一解析；原始输出未保存")
        release, build, precision = identities[0]
        if build != base["star_build"] or precision.lower() != base["precision"].lower() or release != base["star_release"]:
            raise ValueError("STAR 发布号、完整 build 或精度与已核验底稿不一致")
        help_output = _diagnose([str(star), "-help"], cwd) or ""
        flags = [base["required_flags"]["gpgpu_flag"], base["required_flags"]["strict_compatibility_flag"], "-mpi"]
        if not all(re.search(r"(?<![A-Za-z0-9_-])" + re.escape(flag) + r"(?![A-Za-z0-9_-])", help_output) for flag in flags):
            raise ValueError("STAR 帮助未确认必需 GPU / MPI 启动选项")
        platform = _platform(cwd)
        devices, driver_rule = _devices(cwd)
        mpi_version, mpi_path = _mpi(star, mpi_dir)
        context = _scheduler_context(scheduler, cwd)
    if sha256_file(base_path) != base_digest:
        raise ValueError("探测期间底稿发生变化，请重新生成")
    mode = "container" if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() else "native"
    evidence = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_path": str(base_path), "base_sha256": base_digest,
        "human_review_reused": True, "runtime_preflight_passed": False,
        "star": {"release": release, "build": build, "precision": precision.lower(), "required_options_present": flags},
        "platform": platform, "devices": devices, "mpi_directory": str(mpi_path),
        "scheduler_context": context, "launch_mode": mode,
        "meaning": "自动探测事实和试跑配置；不代表人工新批准、运行时预检或真实求解通过",
    }
    payload = copy.deepcopy(base)
    first = devices[0]
    payload["approved_platforms"] = [{
        **platform, "gpu_vendor": first["gpu_vendor"], "gpu_model": first["name"],
        "driver_requirement": driver_rule,
        "match_rule": f"自动探测的试跑配置；OS/架构/发行版匹配，设备型号匹配；当前节点 {len(devices)} 卡同型号同驱动",
        "evidence": str(output / "evidence.json") + "；机器事实由程序生成，人工模板核验按底稿保留",
    }]
    payload["approved_launch"] = {
        "mode": mode, "identity": str(star), "identity_sha256": sha256_file(star),
        "scheduler": context["scheduler"], "mpi": "openmpi", "mpi_version": mpi_version,
        "launch_method": "当前节点自动生成的试跑配置；单节点、每卡一 rank、禁用 MPS；实际分配和占用仍需运行时预检",
        "approved_ranks_per_gpu": 1, "approved_gpu_counts": list(range(1, len(devices) + 1)),
        "mps_policy": "disabled", "single_node_only": True,
        "gpu_count_source": f"当前节点 {first['gpu_vendor']} 只读查询共 {len(devices)} 张物理设备；不等于作业已分配或可见卡数",
    }
    return _publish(output, payload, evidence)
