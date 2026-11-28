"""同模板、同动作、GPU1→GPU0的串行单卡故障对照；不启动生产队列。"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import yaml

from flow_control.cli.taskb_prepare import ROOT, _sha256, timeline, audit_schedule, dump


FIELDS = ("index", "uuid", "temperature.gpu", "power.draw", "power.limit", "fan.speed", "utilization.gpu",
          "memory.used", "clocks.current.sm", "clocks.current.memory", "pstate",
          "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def query(arguments):
    return subprocess.check_output(["nvidia-smi", *arguments], text=True, timeout=15)


def apps():
    output = query(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def require_idle():
    found = apps()
    if found:
        raise RuntimeError(f"diagnostic requires both GPUs free of compute processes; found {found}")


def kernel_events_between(path, start, finish):
    start, finish = datetime.fromisoformat(start), datetime.fromisoformat(finish)
    result = []
    for line in path.read_text(errors="replace").splitlines():
        if "NVRM: Xid" not in line and "GPU is probably locked" not in line:
            continue
        stamp_text = line.split()[0]
        if len(stamp_text) >= 5 and stamp_text[-5] in "+-" and stamp_text[-4:].isdigit():
            stamp_text = stamp_text[:-2] + ":" + stamp_text[-2:]
        stamp = datetime.fromisoformat(stamp_text)
        if start <= stamp <= finish:
            result.append(line)
    return result


def assess_case(case, target_uuid, observed_uuids, returncode):
    record = dict(launcher_return_code=returncode, target_uuid=target_uuid, observed_compute_uuids=sorted(observed_uuids),
                  diagnostic_passed=False, actual_gpu_execution_confirmed=False)
    gpu = case / "raw_star/gpu_execution.json"
    if gpu.is_file():
        evidence = json.loads(gpu.read_text())
        record.update(star_return_code=evidence.get("star_return_code"), gpu_state=evidence.get("state"),
                      gpu_failure_code=evidence.get("failure_code"))
        record["actual_gpu_execution_confirmed"] = evidence.get("state") == "GPU_CONFIRMED"
    path = case / "raw_star/timeseries.csv"
    if not path.is_file():
        record["reason"] = "No runtime samples"
        return record
    with path.open() as f:
        rows = list(csv.DictReader(f))
    finite = bool(rows) and all(value is not None and math.isfinite(float(value)) for row in rows for value in row.values())
    aligned = len(rows) == 1200 and all(abs(float(row["physical_time"]) - (i + 1) * 0.00005) < 1e-8
        and abs(float(row["solver_dt_s"]) - 0.00005) < 1e-10 for i, row in enumerate(rows))
    zero_flow = bool(rows) and all(abs(float(row[f"{prefix}_{jet:02d}"])) < 1e-6
        for row in rows for prefix in ("cmd_massflow", "actual_massflow") for jet in range(1, 25))
    forces = bool(rows) and all(f"fc_load_{zone}" in rows[0] for zone in ("S1L", "S1R", "S2L", "S2R", "S3L", "S3R"))
    snapshot = case / "raw_star/flow_control_result.sim"
    record.update(rows=len(rows), end_time_s=float(rows[-1]["physical_time"]) if rows else None,
        all_finite=finite, time_rule_passed=aligned, all_24_flows_zero=zero_flow, six_zones_present=forces,
        correct_device_observed=observed_uuids == {target_uuid}, result_snapshot_exists=snapshot.is_file())
    eligible = record.get("gpu_state") == "GPU_CONFIRMED" or record.get("gpu_failure_code") == "GPU_EXECUTION_UNCONFIRMED"
    record["diagnostic_passed"] = (record.get("star_return_code") == 0 and eligible and finite and aligned
        and zero_flow and forces and observed_uuids == {target_uuid} and snapshot.is_file())
    record["scope"] = "仅短程数据和稳定性对照；不表示生产验收、模型可用或GPU日志已确认"
    return record


def cleanup_case(case):
    """收回本Case的子进程及MPI孤儿；不依赖父进程是否仍存在。"""
    selected = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            cwd = os.readlink(proc / "cwd")
            if cwd not in (str(case), str(case / "raw_star")):
                continue
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            selected.append((int(proc.name), fields[19]))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        active = []
        for pid, start in reversed(selected):
            proc = Path("/proc") / str(pid)
            try:
                fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
                if fields[0] != "Z" and fields[19] == start:
                    os.kill(pid, sig)
                    active.append(pid)
            except (FileNotFoundError, ProcessLookupError):
                pass
        if not active:
            break
        time.sleep(2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--manifest-template", type=Path, required=True)
    parser.add_argument("--starccm-path", required=True)
    parser.add_argument("--kernel-log", type=Path, required=True)
    parser.add_argument("--kernel-unit", required=True)
    args = parser.parse_args(argv)
    out, sim = args.out.resolve(), args.sim.resolve()
    if out.exists() or not out.name.startswith("taskB"):
        parser.error("requires a new taskB output directory")
    if not args.kernel_log.is_file():
        parser.error("requires the independently captured kernel log")
    qualification = args.qualification.resolve()
    if json.loads(qualification.read_text())["sim_review"]["sim_sha256"] != _sha256(sim):
        parser.error("template hash does not match user-reviewed qualification")
    require_idle()
    identities = list(csv.reader(query(["--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"]).splitlines(), skipinitialspace=True))
    devices = {int(index): dict(index=int(index), uuid=uuid, pci=bus) for index, uuid, bus in identities}
    if set(devices) != {0, 1}:
        parser.error("this diagnostic is scoped to the confirmed two-GPU machine")
    out.mkdir()
    record = dict(state="PREPARING", order=[1, 0], results=[], devices=devices, current_case=None,
                  temperature_stop_c=90, initial_temperature_max_c=50, per_case_timeout_s=7200,
                  driver_changed=False, power_limit_changed=False, production_queue_started=False)
    def save(state, **extra):
        record.update(state=state, **extra)
        dump(out / "taskB_gpu_test_state.json", record)
        print(now(), state, extra, flush=True)

    def workflow(arguments, case, env):
        with (case / "taskB_prepare.log").open("a") as log:
            subprocess.run([sys.executable, str(ROOT / "scripts/workflow.py"), *arguments], cwd=case,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    current_case = None
    def stop(signum, frame):
        if current_case:
            cleanup_case(current_case)
        save("STOPPED_BY_SIGNAL", signal=signum)
        raise SystemExit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        for index in (1, 0):
            require_idle()
            case = out / f"taskB_gpu{index}_nojet"
            case.mkdir()
            current_case = case
            config = timeline(0, 0.06, [])
            config["taskB"] = dict(purpose="clean single-GPU comparison", physical_gpu=index,
                                    physical_uuid=devices[index]["uuid"], logical_cuda_device=0,
                                    root_template_sha256=_sha256(sim), checkpoint_interval_s=0.01)
            config_path = case / "taskB_actions.yaml"
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index]["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
            workflow(["actions", "--config", str(config_path), "--output-dir", str(case)], case, env)
            dump(case / "taskB_action_audit.json", audit_schedule(case / "input/actuation_schedule.csv",
                 dict(start=0, end=0.06, events=[], batch="diagnostic")))
            common = ["--schedule", str(case / "input/actuation_schedule.csv"), "--sim", str(sim),
                "--starccm-path", args.starccm_path, "--region", "区域", "--np", "1", "--scheduler", "manual",
                "--compute-backend", "gpu", "--gpgpu", "0:nomps", "--mpi-driver", "openmpi",
                "--gpu-qualification", str(qualification), "--use-schedule-time-steps", "--checkpoint-interval", "0.01",
                "--manifest-template", str(args.manifest_template.resolve())]
            workflow(["ccm", *common, "--out", str(case / "dry_run"), "--execution-mode", "dry-run"], case, env)
            import shlex
            context = dict(REPO=str(ROOT), CASE=str(case), CCM_PYTHON=sys.executable, PHYSICAL_GPU_INDEX=str(index),
                CUDA_VISIBLE_DEVICES=devices[index]["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
            (case / "command_context.env").write_text("\n".join("export " + k + "=" + shlex.quote(v) for k, v in context.items())
                + "\nCOMMON=(" + shlex.join(common) + ")\n")
            (case / "AGENT_HANDOFF.md").write_text(f"# Task B单卡对照\n- 用户授权：先GPU1后GPU0，串行测试。\n"
                f"- 实际物理GPU：{index} / {devices[index]['uuid']} / {devices[index]['pci']}；CUDA内编号0。\n"
                f"- 模板：{sim}；不改变驱动、物理模型或功耗上限。\n"
                "- 全关0→0.06 s，dt=5e-5，1200步；每0.01s快照，保留最近两份。\n"
                "- 生产队列保持停止；短程通过不代表长期稳定或GPU日志确认。\n")
            # 两卡均须空闲；同样从不超过50°C的目标卡开始，保持现有300W上限。
            deadline = time.monotonic() + 600
            while True:
                temperatures = {int(a): float(b) for a,b in csv.reader(query(["--query-gpu=index,temperature.gpu", "--format=csv,noheader,nounits"]).splitlines())}
                if temperatures[index] <= 50:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("target did not cool to the defined starting condition")
                save("WAITING_COOLDOWN", current_case=str(case), target=index)
                time.sleep(5)
            require_idle()
            command = ["nohup", sys.executable, "-u", str(ROOT / "scripts/workflow.py"), "ccm", *common,
                       "--out", str(case / "raw_star"), "--execution-mode", "run"]
            started = time.monotonic()
            save("RUNNING_GPU", current_case=str(case), current_gpu=index, started_at=now())
            observed = set()
            aborted = None
            with (case / "run_console.log").open("x") as log, (case / "gpu_telemetry.csv").open("w") as telemetry:
                writer = csv.writer(telemetry)
                writer.writerow(["observed_at", *FIELDS])
                proc = subprocess.Popen(command, cwd=case, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                (case / "launcher.pid").write_text(str(proc.pid) + "\n")
                dump(case / "taskB_actual_launch.json", dict(command=command, pid=proc.pid, physical_device=devices[index],
                    cuda_visible_devices=env["CUDA_VISIBLE_DEVICES"], started_at=now()))
                while proc.poll() is None:
                    sample_time = now()
                    measurements = list(csv.reader(query(["--query-gpu=" + ",".join(FIELDS), "--format=csv,noheader,nounits"]).splitlines(), skipinitialspace=True))
                    writer.writerows([[sample_time, *row] for row in measurements]);telemetry.flush()
                    compute = apps()
                    with (case / "gpu_processes.jsonl").open("a") as f:
                        f.write(json.dumps(dict(observed_at=sample_time, apps=compute)) + "\n")
                    observed.update(row[0] for row in compute)
                    target = next(row for row in measurements if int(row[0]) == index)
                    if float(target[2]) >= 90:
                        aborted = "core temperature reached conservative diagnostic stop threshold 90C"
                    if time.monotonic() - started > 7200:
                        aborted = "diagnostic per-case timeout 2h"
                    if observed - {devices[index]["uuid"]}:
                        aborted = "unexpected compute use of non-target GPU; diagnostic isolation failed"
                    if aborted:
                        cleanup_case(case)
                        proc.wait(timeout=60)
                        break
                    time.sleep(3)
                returncode = proc.wait()
            result = assess_case(case, devices[index]["uuid"], observed, returncode)
            time.sleep(1)
            finished_at = now()
            kernel_active = subprocess.run(["systemctl", "is-active", args.kernel_unit], capture_output=True, text=True).stdout.strip() == "active"
            kernel_events = kernel_events_between(args.kernel_log, record["started_at"], finished_at)
            result.update(physical_index=index, started_at=record["started_at"], finished_at=now(),
                          elapsed_wall_s=time.monotonic() - started, aborted_reason=aborted,
                          kernel_capture_active=kernel_active, kernel_events=kernel_events)
            if aborted or not kernel_active or kernel_events:
                result["diagnostic_passed"] = False
            cleanup_case(case)
            dump(case / "taskB_diagnostic_result.json", result)
            record["results"].append(result)
            save("CASE_COMPLETE", current_case=str(case), current_gpu=index)
            require_idle()
            current_case = None
        save("COMPARISON_COMPLETE", current_case=None)
        dump(out / "taskB_comparison.json", dict(results=record["results"],
             interpretation="一次干净单卡短跑对照；不直接断言硬件/驱动根因，不能作为长期生产稳定性验收。"))
    except Exception as error:
        if current_case:
            cleanup_case(current_case)
        save("STOPPED_ON_FAILURE", error=str(error))
        raise
    return 0
