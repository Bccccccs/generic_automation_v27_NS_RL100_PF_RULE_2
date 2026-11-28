"""systemd ExecStopPost 记录进程退出事实，不改写 STAR/GPU 原始证据。"""

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--unit", required=True)
    args = parser.parse_args(argv)
    case = args.case.resolve()
    if not case.is_dir():
        parser.error("Case directory does not exist")
    record = dict(recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), unit=args.unit,
                  service_result=os.environ.get("SERVICE_RESULT"), exit_code=os.environ.get("EXIT_CODE"),
                  exit_status=os.environ.get("EXIT_STATUS"), case=str(case), raw_evidence_modified=False)
    path = case / "raw_star/timeseries.csv"
    count, last = 0, None
    if path.is_file():
        with path.open() as f:
            for row in csv.DictReader(f):
                if row.get("physical_time"):
                    count, last = count + 1, row["physical_time"]
    record.update(recorded_rows=count, last_physical_time=last)
    state = case / "raw_star/gpu_execution.json"
    if state.is_file():
        try:
            evidence = json.loads(state.read_text())
            record.update(gpu_state=evidence.get("state"), gpu_failure_code=evidence.get("failure_code"),
                          star_return_code=evidence.get("star_return_code"))
        except (ValueError, OSError):
            record["gpu_evidence_read_error"] = True
    record["restart_snapshots"] = [str(p.relative_to(case)) for p in (case / "raw_star/checkpoints").glob("*.sim")]
    queue_state = case / "taskB_queue/taskB_queue_state.json"
    if queue_state.is_file():
        try:
            record["queue_state_at_exit"] = json.loads(queue_state.read_text())
        except (ValueError, OSError):
            record["queue_state_read_error"] = True
    diagnostic_state = case / "taskB_comparison/taskB_gpu_test_state.json"
    if diagnostic_state.is_file():
        try:
            record["diagnostic_state_at_exit"] = json.loads(diagnostic_state.read_text())
        except (ValueError, OSError):
            record["diagnostic_state_read_error"] = True
    target = case / "taskB_process_exit.json"
    with target.open("x") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")
    with (case / "AGENT_HANDOFF.md").open("a") as f:
        f.write(f"\n## 进程退出记录\n- 时间：{record['recorded_at']}；systemd unit：{args.unit}。\n"
                f"- SERVICE_RESULT={record['service_result']}；EXIT_CODE={record['exit_code']}；EXIT_STATUS={record['exit_status']}。\n"
                f"- 记录行数：{count}；最后物理时间：{last}。\n- 详情：taskB_process_exit.json；原始GPU证据未改写。\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return 0
