"""Task B 单家族串行队列：保留前缀/先导科学验收关口，不并行占卡。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

from flow_control.cli.taskb_prepare import ROOT, _sha256, dump


CORE_BATCHES = ("single_amplitude", "single_width", "pairs_first", "pairs_remaining",
                "switching", "periodic_low", "periodic_high_expansion")
PILOT = ("taskB_pilot_off", "taskB_single_J02_q1p43_w0p1",
         "taskB_single_J09_q1p43_w0p1", "taskB_pair_J02_J09")


def ordered_cases(items):
    lookup = {x["id"]: x for x in items}
    ordered = [lookup[x] for x in (*PILOT, "taskB_reference_long")]
    for group in CORE_BATCHES:
        ordered.extend(x for x in items if x["batch"] == group and x["id"] not in PILOT)
    if len({x["id"] for x in ordered}) != len(ordered):
        raise ValueError("duplicate case in queue")
    return ordered


def validate_raw(case, expected_rows, expected_end, *, hash_snapshot=True):
    """不改 GPU 证据；仅核验完整 CFD 原始数据、时间与命令/实际流量。"""
    raw = case / "raw_star"
    state = json.loads((raw / "gpu_execution.json").read_text())
    if state.get("star_return_code") != 0:
        raise ValueError("STAR did not exit successfully")
    if state.get("state") != "GPU_CONFIRMED" and state.get("failure_code") != "GPU_EXECUTION_UNCONFIRMED":
        raise ValueError("unexpected GPU failure; not eligible for data-only integrity review")
    snapshot = raw / "flow_control_result.sim"
    if not snapshot.is_file() or snapshot.stat().st_size == 0:
        raise ValueError("missing result snapshot")
    with (case / "input/actuation_schedule.csv").open() as f:
        schedule = list(csv.DictReader(f))
    with (raw / "timeseries.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected_rows or len(schedule) != expected_rows:
        raise ValueError("incomplete row count")
    if not all(f"fc_load_{zone}" in rows[0] for zone in ("S1L", "S1R", "S2L", "S2R", "S3L", "S3R")):
        raise ValueError("missing six-zone force reports")
    for index, (row, command) in enumerate(zip(rows, schedule)):
        end, dt = float(command["t_end"]), float(command["t_end"]) - float(command["t_start"])
        if abs(float(row["physical_time"]) - end) > 1e-8 or abs(float(row["solver_dt_s"]) - dt) > 1e-10:
            raise ValueError(f"actual STAR time mismatch at row {index}")
        for key, value in row.items():
            try:
                number = float(value)
            except (ValueError, TypeError):
                raise ValueError(f"non-numeric raw field {key} at row {index}") from None
            if not math.isfinite(number):
                raise ValueError(f"non-finite raw field {key} at row {index}")
        for jet in range(1, 25):
            wanted = float(command[f"cmd_massflow_{jet:02d}"])
            if abs(float(row[f"cmd_massflow_{jet:02d}"]) - wanted) > 1e-8:
                raise ValueError("commanded mass flow mismatch")
            # STAR 边界质量通量以流出域为正；算法侧喷入为正。
            actual = -float(row[f"actual_massflow_{jet:02d}"])
            if abs(actual - wanted) > max(1e-5, abs(wanted) * 0.01):
                raise ValueError(f"actual mass flow mismatch J{jet:02d} at row {index}")
    if abs(float(rows[-1]["physical_time"]) - expected_end) > 1e-8:
        raise ValueError("wrong final physical time")
    result = dict(rows=len(rows), end_time=expected_end, snapshot=str(snapshot),
                  cfd_integrity_passed=True, actual_gpu_execution_confirmed=state.get("state") == "GPU_CONFIRMED",
                  gpu_failure_code=state.get("failure_code"))
    if hash_snapshot:
        result["snapshot_sha256"] = _sha256(snapshot)
        result["input_sim_sha256"] = state.get("inputs", {}).get("sim_sha256")
    return result


def gate_passed(path, snapshot_hash):
    if not path.is_file():
        return False
    data = json.loads(path.read_text())
    return (data.get("passed") is True and data.get("snapshot_sha256") == snapshot_hash
            and bool(data.get("reviewer")) and bool(data.get("evidence")))


def check_live_row(case):
    """只读最近完整数据行，运行中发现非有限数或步长异常立即中止队列。"""
    path = case / "raw_star/timeseries.csv"
    if not path.is_file():
        return
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode().strip()]))
        stream.seek(max(stream.tell(), path.stat().st_size - 32768))
        lines = stream.read().split(b"\n")[:-1]
    if not lines:
        return
    values = next(csv.reader([lines[-1].decode()]))
    if len(values) != len(header) or values == header:
        return
    row = dict(zip(header, values))
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("live watchdog: non-finite CFD sample")
    physical, dt = float(row["physical_time"]), float(row["solver_dt_s"])
    expected = 0.00005 if physical <= 0.5 + 1e-8 else 0.0001
    if abs(dt - expected) > 1e-10:
        raise ValueError("live watchdog: wrong solver time step")


def stop_solver_tree(case):
    """只对已核对 Case 路径的启动器及其子进程发信号，失败停止不复用目录。"""
    # STAR 已返回时，启动器可能仍在写失败清单；不要用清理信号覆盖原始故障。
    evidence_path = case / "raw_star/gpu_execution.json"
    if evidence_path.is_file():
        try:
            evidence = json.loads(evidence_path.read_text())
            if evidence.get("star_return_code") is not None:
                return
        except (ValueError, OSError):
            pass
    path = case / "launcher.pid"
    if not path.is_file():
        return
    root_pid = int(path.read_text())
    proc = Path(f"/proc/{root_pid}/cmdline")
    if not proc.is_file() or str(case).encode() not in proc.read_bytes():
        return
    pairs = subprocess.check_output(["ps", "-eo", "pid=,ppid="], text=True).splitlines()
    children = {}
    for line in pairs:
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    targets, pending = [], [root_pid]
    while pending:
        pid = pending.pop()
        pending.extend(children.get(pid, []))
        targets.append(pid)
    for sig in (signal.SIGINT, signal.SIGTERM):
        for pid in reversed(targets):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--prefix-case", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="新的taskB队列目录")
    parser.add_argument("--starccm-path", required=True)
    parser.add_argument("--np", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    batch, prefix, out = args.batch.resolve(), args.prefix_case.resolve(), args.out.resolve()
    if (out.exists() and not args.resume) or (args.resume and not out.is_dir()) or not out.name.startswith("taskB") or args.np != 2:
        parser.error("需新的taskB队列目录；本批只授权双卡串行")
    items = json.loads((batch / "taskB_conditions.json").read_text())
    ordered = ordered_cases(items)
    qualification = batch / "taskB_qualification/qualification.json"
    if not qualification.is_file() or not (prefix / "launcher.pid").is_file():
        parser.error("缺少已确认资格或正在运行的前缀启动记录")
    if not args.resume:
        out.mkdir()
    record = dict(state="WAITING_PREFIX", prefix=str(prefix), current_case=None, completed=[],
                  queued=[x["id"] for x in ordered], gpu_count=2, current_family_only=True,
                  other_six_independent_families="尚未建立，不会伪造重复",
                  deferred_batches=["asymmetric_candidates", "midpoint_candidates", "triple_conditional"],
                  rl_ready=False, cfd_replacement_accepted=False)
    plan_path = out / "taskB_queue_plan.json"
    if args.resume:
        if not plan_path.is_file():
            raise ValueError("resume queue plan missing")
        previous_plan = json.loads(plan_path.read_text())
        previous_ids = [item["id"] for item in previous_plan["cases"]]
        current_ids = [item["id"] for item in ordered]
        if previous_ids != current_ids:
            raise ValueError("resume queue plan mismatch")
        for previous_item, current_item in zip(previous_plan["cases"], ordered):
            if Path(previous_item["case"]).resolve() != Path(current_item["case"]).resolve():
                raise ValueError(f"resume case path mismatch: {current_item['id']}")
        if Path(previous_plan["prefix"]).resolve() != prefix:
            raise ValueError("resume queue prefix mismatch")
    else:
        dump(plan_path, dict(cases=ordered, prefix=str(prefix),
            scope="当前0.6s快照家族：75基础激励+长参考+先导短参考；共享前缀只执行一次。两处科学验收后继续。"))
    def save(state, **extra):
        record.update(state=state, **extra)
        dump(out / "taskB_queue_state.json", record)
        print(state, extra, flush=True)

    def workflow(command, case):
        with (case / "taskB_sequence_processing.log").open("a") as log:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/workflow.py"), *command],
                                    cwd=case, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"workflow {command[0]} failed; see {case / 'taskB_sequence_processing.log'}")

    def package_and_check(case):
        from flow_control.star_ingest.manifest_builder import finalize_manifest
        raw = case / "raw_star"
        manifest_path = case / "taskB_packaging_manifest.yaml"
        finalize_manifest(preflight_path=raw / "case_manifest.preflight.yaml",
            snapshot_path=raw / "sim_template_snapshot.yaml", output_path=manifest_path,
            runtime_log_path=raw / "starccm_flow_control.log")
        manifest = yaml.safe_load(manifest_path.read_text())
        execution = yaml.safe_load((raw / "case_manifest.yaml").read_text())
        manifest["runtime"] = execution.get("runtime", {})
        manifest["taskB_gpu_evidence"] = json.loads((raw / "gpu_execution.json").read_text()).get("state")
        manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
        workflow(["organize", "--input-dir", str(case / "input"), "--star-output-dir", str(case / "raw_star"),
                  "--output-dir", str(case), "--sample-ownership", "embedded", "--manifest", str(manifest_path)], case)
        workflow(["check", "--case-dir", str(case), "--mode", "ccm"], case)
        report = json.loads((case / "quality_report.json").read_text())
        if report.get("run_success_flag") is not True:
            raise ValueError("quality report did not pass")

    def wait_for_terminal(case):
        while True:
            check_live_row(case)
            path = case / "raw_star/gpu_execution.json"
            if path.is_file():
                state = json.loads(path.read_text())
                if state.get("state") in ("FAILED", "BLOCKED", "GPU_CONFIRMED"):
                    return
            pid = int((case / "launcher.pid").read_text())
            proc = Path(f"/proc/{pid}/cmdline")
            if not proc.is_file() or not proc.read_bytes():
                raise ValueError("launcher exited without a terminal GPU record")
            time.sleep(5)

    def await_review(name, digest):
        path = out / name
        while not gate_passed(path, digest):
            time.sleep(5)

    current = None
    def stop(signum, frame):
        if current is not None and current.poll() is None:
            os.killpg(current.pid, signal.SIGINT)
        save("STOPPED_BY_SIGNAL", signal=signum)
        raise SystemExit(130)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if args.resume:
        state_path = out / "taskB_queue_state.json"
        if not state_path.is_file():
            raise ValueError("resume state missing")
        previous = json.loads(state_path.read_text())
        if previous.get("current_case") is not None or previous.get("completed"):
            raise ValueError("resume currently supports prefix-only recovery")
        if Path(previous["prefix"]).resolve() != prefix:
            raise ValueError("resume prefix mismatch")
        record.update(previous)
    else:
        save("WAITING_PREFIX")
    try:
        if not args.resume:
            wait_for_terminal(prefix)
        evidence = validate_raw(prefix, 11000, 0.6)
        dump(out / "taskB_prefix_integrity.json", evidence)
        if args.resume:
            quality_path = prefix / "quality_report.json"
            if not quality_path.is_file():
                raise ValueError("resume prefix quality report missing")
            quality = json.loads(quality_path.read_text())
            if (quality.get("run_success_flag") is not True
                    or quality.get("num_physics_blocking_issues") != 0
                    or quality.get("num_ccm_contract_blocking_issues") != 0):
                raise ValueError("resume prefix quality check not passed")
        else:
            package_and_check(prefix)
        digest = evidence["snapshot_sha256"]
        save("WAITING_PREFIX_FLOW_REVIEW", evidence=str(out / "taskB_prefix_integrity.json"))
        await_review("taskB_prefix_flow_review.json", digest)
        for index, item in enumerate(ordered):
            case = Path(item["case"])
            if any((case / name).exists() for name in ("launcher.pid", "run_console.log", "raw_star")):
                raise ValueError(f"case already has execution records; refuse reuse: {case}")
            common = ["--schedule", str(case / "input/actuation_schedule.csv"), "--sim", evidence["snapshot"],
                "--starccm-path", args.starccm_path, "--region", "区域", "--np", str(args.np), "--scheduler", "manual",
                "--compute-backend", "gpu", "--gpgpu", "auto:2:nomps", "--mpi-driver", "openmpi",
                "--gpu-qualification", str(qualification), "--use-schedule-time-steps",
                "--checkpoint-interval", "0.1",
                "--manifest-template", str(batch / "taskB_manifest_template.yaml")]
            dump(case / "taskB_snapshot_lineage.json", dict(parent_prefix=str(prefix), snapshot_sha256=digest,
                 root_template_sha256=evidence["input_sim_sha256"],
                 absolute_time_s=0.6, family="taskB_current_initial_trajectory"))
            import shlex
            context = (case / "command_context.env").read_text()
            lines = [line for line in context.splitlines() if not line.startswith(("SIM=", "COMMON="))]
            (case / "command_context.env").write_text("\n".join(lines) + "\nSIM=" + shlex.quote(evidence["snapshot"])
                + "\nCOMMON=(" + shlex.join(common) + ")\n")
            workflow(["ccm", *common, "--out", str(case / "dry_run_sequence"), "--execution-mode", "dry-run"], case)
            command = ["nohup", sys.executable, "-u", str(ROOT / "scripts/workflow.py"), "ccm", *common,
                       "--out", str(case / "raw_star"), "--execution-mode", "run"]
            save("RUNNING_CASE", current_case=item["id"], current_index=index)
            with (case / "run_console.log").open("x") as log:
                current = subprocess.Popen(command, cwd=case, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                (case / "launcher.pid").write_text(str(current.pid) + "\n")
                dump(case / "taskB_actual_launch.json", dict(command=command, pid=current.pid,
                     started_at=time.time(), queue=str(out), snapshot_sha256=digest))
                while current.poll() is None:
                    check_live_row(case)
                    time.sleep(5)
                dump(case / "taskB_launcher_exit.json", dict(recorded_at=time.time(),
                    launcher_return_code=current.returncode,
                    termination_signal=signal.Signals(-current.returncode).name if current.returncode < 0 else None,
                    source="observed subprocess return code", queue=str(out)))
            current = None
            result = validate_raw(case, item["audit"]["rows"], item["end"])
            dump(case / "taskB_cfd_integrity.json", result)
            package_and_check(case)
            record["completed"].append(item["id"])
            record["queued"].remove(item["id"])
            with (case / "AGENT_HANDOFF.md").open("a") as f:
                f.write(f"\n## 串行执行\n- 队列：{out}；前缀：{prefix}；同快照SHA-256：{digest}。\n"
                        "- CFD原始数据完整性与标准质检通过；GPU执行证据是否确认见原始gpu_execution.json，未改写其状态。\n")
            save("CASE_DATA_ACCEPTED", current_case=item["id"])
            if index == len(PILOT) - 1:
                save("WAITING_PILOT_REVIEW", pilot_cases=list(PILOT))
                await_review("taskB_pilot_review.json", digest)
        save("CURRENT_FAMILY_COMPLETE_REPEATS_PENDING", current_case=None)
    except Exception as error:
        stop_solver_tree(prefix if record.get("current_case") is None else Path(next(
            item["case"] for item in ordered if item["id"] == record["current_case"])))
        save("STOPPED_ON_FAILURE", error=str(error))
        raise
    return 0
