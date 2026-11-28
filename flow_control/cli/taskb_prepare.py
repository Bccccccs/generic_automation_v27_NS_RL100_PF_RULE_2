"""Task B 动作清单、分叉配置及离线核验；绝不启动 STAR。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
JETS = (2, 3, 9, 11, 17, 19)
LEVELS = (0.715, 1.43, 2.145, 2.86)
FIRST_PAIRS = ((2, 3), (9, 11), (17, 19), (2, 9), (9, 17), (2, 17))


def number(value):
    return f"{value:g}".replace(".", "p")


def pulse(jets, levels, width=0.1, start=0.6):
    return [(start, start + width, dict(zip(jets, levels)))]


def single_id(jet, level, width=0.1):
    return f"taskB_single_J{jet:02d}_q{number(level)}_w{number(width)}"


def conditions(start=0.6):
    """候选列表含先导复用关系；尚未选中的扩批没有执行授权。"""
    out = []

    def add(name, batch, events, end, purpose, controls=(), status="准备", **extra):
        out.append(dict(id=name, batch=batch, events=events, start=start, end=round(end, 10),
                        purpose=purpose, controls=list(controls), status=status, **extra))

    add("taskB_pilot_off", "pilot", [], start + 0.4,
        "先导四分支的同快照全关对照；检查自由演化与流量回零。")
    add("taskB_reference_long", "reference", [], start + 4.3,
        "同家族全部动作的逐时刻配对参考，覆盖最长周期喷气及关断恢复。")
    for jet in JETS:
        for level in LEVELS:
            name = single_id(jet, level)
            add(name, "single_amplitude", pulse((jet,), (level,), start=start), start + 0.4,
                f"J{jet:02d} 在 {level:g} kg/s 下喷 0.1 s，辨识幅值缩放、饱和、响应方向及恢复。",
                ["taskB_reference_long"],
                pilot=jet in (2, 9) and level == 1.43,
                high_flow_review=level > 1.43)
        for width in (0.05, 0.2):
            add(single_id(jet, 1.43, width), "single_width", pulse((jet,), (1.43,), width, start),
                start + width + 0.3,
                f"J{jet:02d} 固定 1.43 kg/s 喷 {width:g} s，分离开启幅值与脉冲持续时间的影响。",
                ["taskB_reference_long"])
    for pair in itertools.combinations(JETS, 2):
        name = "taskB_pair_" + "_".join(f"J{x:02d}" for x in pair)
        add(name, "pairs_first" if pair in FIRST_PAIRS else "pairs_remaining",
            pulse(pair, (1.43, 1.43), start=start), start + 0.4,
            "同快照双喷与两个单喷、全关比较，计算 F_AB−F_A−F_B+F_0；区分区内/跨区耦合。",
            ["taskB_reference_long", *(single_id(j, 1.43) for j in pair)], pilot=pair == (2, 9))
    for first, second in ((2, 9), (9, 2), (9, 17), (17, 9)):
        for gap in (0, 0.05, 0.3):
            events = pulse((first,), (1.43,), start=start)
            events += pulse((second,), (1.43,), start=start + 0.1 + gap)
            add(f"taskB_switch_J{first:02d}_J{second:02d}_gap{number(gap)}", "switching",
                events, start + 0.2 + gap + 0.3,
                f"J{first:02d}→J{second:02d}，间隔 {gap:g} s；识别顺序、对流记忆和恢复时间影响。",
                ["taskB_reference_long"])
    for frequency in (2.5, 5, 10):
        cycles = int(4 * frequency)
        for level in LEVELS:
            events = [(start + k / frequency, start + (k + 0.5) / frequency, {11: level})
                      for k in range(cycles)]
            add(f"taskB_periodic_J11_f{number(frequency)}_q{number(level)}",
                "periodic_low" if level <= 1.43 else "periodic_high_expansion", events, start + 4.3,
                f"J11 {frequency:g} Hz、50% 占空比、开启 {level:g} kg/s，4 s/{cycles} 周期；测幅值、相位、逐周期漂移与耗气量。",
                ["taskB_reference_long"], status="准备" if level <= 1.43 else "扩批待预算",
                cycles=cycles, frequency_hz=frequency, high_flow_review=level > 1.43)
    # 两个最差双口组合只能在独立开发集计分后选择；预备全部候选，禁止提前任意指定。
    for pair in itertools.combinations(JETS, 2):
        for levels in ((0.715, 2.145), (2.145, 0.715)):
            add("taskB_asymmetric_" + "_".join(f"J{j:02d}q{number(q)}" for j, q in zip(pair, levels)),
                "asymmetric_candidates", pulse(pair, levels, start=start), start + 0.4,
                "总流量固定 2.86 kg/s，交换双口分配，区分总量效应与空间分配效应；仅选开发误差最大的两对。",
                ["taskB_reference_long", *(single_id(j, q) for j, q in zip(pair, levels))],
                status="待开发集选两对", high_flow_review=True)
    for jets in ((2, 9, 17), (3, 11, 19)):
        add("taskB_triple_" + "_".join(f"J{j:02d}" for j in jets), "triple_conditional",
            pulse(jets, (1.43,) * 3, start=start), start + 0.4,
            "检验三口联合控制及高阶耦合；须先确认控制需求和总流量 4.29 kg/s 许可。",
            ["taskB_reference_long"], status="待用户确认总流量与需求")
    for jet in JETS:
        for level in (1.0725, 1.7875, 2.5025):
            add(single_id(jet, level), "midpoint_candidates", pulse((jet,), (level,), start=start), start + 0.4,
                "相邻四档之间的中点候选；仅根据训练/开发曲率与误差决定加密，不读取封存分数。",
                ["taskB_reference_long"], status="待开发集选档", high_flow_review=level > 1.43)
    return out


def timeline(start, end, events):
    """把所有边沿和 0.5 s 步长切换切成可审计的常值窗口。"""
    edges = {round(start, 10), round(end, 10)}
    if start < 0.5 < end:
        edges.add(0.5)
    for on, off, _ in events:
        if on < start - 1e-10 or off > end + 1e-10 or off <= on:
            raise ValueError("event outside trajectory or non-positive pulse width")
        edges.update((round(on, 10), round(off, 10)))
    edges = sorted(edges)
    intervals = []
    for left, right in zip(edges, edges[1:]):
        values = {}
        for on, off, massflows in events:
            if on - 1e-10 <= left and left < off - 1e-10:
                for jet, value in massflows.items():
                    key = f"J{int(jet):02d}"
                    if key in values:
                        raise ValueError("overlapping commands for a nozzle")
                    values[key] = value
        intervals.append(dict(end=right, time_step=0.00005 if left < 0.5 else 0.0001, massflows=values))
    return dict(actuation=dict(mode="explicit_timeline", n_jets=24, start_time=start,
                              time_step=0.00005, window_duration=0.1, intervals=intervals,
                              max_active_jets=3 if any(len(x[2]) == 3 for x in events) else 2,
                              max_total_mass_flow=4.29 if any(len(x[2]) == 3 for x in events) else 2.86))


def audit_schedule(path, condition):
    """独立逐行检查原始事件，不依赖生成器摘要判定通过。"""
    count, gas, previous, peak = 0, 0.0, condition["start"], 0.0
    step_counts = {"0.00005": 0, "0.0001": 0}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            left, right = float(row["t_start"]), float(row["t_end"])
            dt = 0.00005 if left < 0.5 - 1e-12 else 0.0001
            if abs(left - previous) > 1e-10 or abs(right - left - dt) > 1e-10:
                raise ValueError(f"time grid mismatch at row {count}")
            if abs(float(row["time"]) - left) > 1e-10:
                raise ValueError("time must equal t_start")
            expected = {}
            for on, off, values in condition["events"]:
                if on - 1e-10 <= left < off - 1e-10:
                    expected.update({int(jet): value for jet, value in values.items()})
            total = 0.0
            for jet in range(1, 25):
                value = float(row[f"cmd_massflow_{jet:02d}"])
                wanted = expected.get(jet, 0.0)
                if not math.isfinite(value) or abs(value - wanted) > 1e-10:
                    raise ValueError(f"J{jet:02d} flow mismatch at row {count}")
                if int(row[f"JET_{jet:02d}"]) != int(wanted != 0):
                    raise ValueError(f"J{jet:02d} switch mismatch at row {count}")
                total += abs(value)
            limit = 4.29 if condition["batch"] == "triple_conditional" else 2.86
            if total > limit + 1e-10:
                raise ValueError("total flow limit exceeded")
            gas += total * dt
            peak = max(peak, total)
            step_counts["0.00005" if dt == 0.00005 else "0.0001"] += 1
            count += 1
            previous = right
    if abs(previous - condition["end"]) > 1e-10 or count == 0:
        raise ValueError("end time mismatch or empty schedule")
    return dict(passed=True, rows=count, duration_s=round(previous - condition["start"], 10),
                step_counts=step_counts, commanded_gas_kg=round(gas, 9), peak_total_kg_s=peak)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="不存在的 taskB 新目录")
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--starccm-path", required=True)
    parser.add_argument("--np", type=int, default=2)
    parser.add_argument("--region", default="区域", help="候选区域，须在实际模板核验")
    args = parser.parse_args(argv)
    out, sim = args.out.resolve(), args.sim.resolve()
    if out.exists() or not out.name.startswith("taskB") or not sim.is_file() or args.np < 1:
        parser.error("需不存在的 taskB 新目录、实际模板与正的 GPU 数")
    out.mkdir(parents=True)
    template_hash = hashlib.file_digest(sim.open("rb"), "sha256").hexdigest() if sys.version_info >= (3, 11) else _sha256(sim)
    prefix = dict(id="taskB_prefix", batch="prefix", start=0.0, end=0.6, events=[],
                  purpose="全关初始化并检验 0.5 s 步长切换；在候选首喷时间 0.6 s 保存同流场分叉快照。",
                  controls=[], status="运行环境与初始化待核验")
    items = [prefix, *conditions()]
    baseline_template = yaml.safe_load((ROOT / "configs/week4/case_manifest_template.yaml").read_text())
    manifest = dict(baseline_template)
    manifest["reference_cases"] = {}
    manifest["star"] = dict(version="21.04.007", sim_file=sim.name, sim_file_hash_sha256=template_hash,
                            geometry_version="未核验", mesh_version="未核验", region_names=[args.region],
                            coordinate_system="Laboratory", template_inspection_status="未核验")
    manifest["solver_time"] = dict(time_step=None, sampling_interval="per_schedule_row",
                                    sample_ownership_rule="right_closed", absolute_time=True,
                                    time_step_segments=[dict(start=0, end=0.5, dt=0.00005), dict(start=0.5, dt=0.0001)])
    manifest["provenance"] = dict(git_commit=_git_head(), task="taskB", root_template_sha256=template_hash)
    manifest_path = out / "taskB_manifest_template.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
    qualification = out / "taskB_qualification" / "qualification.json"
    prefix_snapshot = out / "taskB_prefix/raw_star/flow_control_result.sim"
    for index, item in enumerate(items):
        case = out / item["id"]
        case.mkdir()
        config = timeline(item["start"], item["end"], item["events"])
        config["taskB"] = dict(id=item["id"], purpose=item["purpose"], status=item["status"],
                               parent_family="待绑定独立家族", root_template_sha256=template_hash,
                               snapshot=sim.as_posix() if item is prefix else prefix_snapshot.as_posix(),
                               paired_controls=item["controls"], candidate_first_jet_time=0.6)
        config_path = case / "taskB_actions.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        _workflow(["actions", "--config", str(config_path), "--output-dir", str(case)], case / "taskB_prepare.log")
        audit = audit_schedule(case / "input/actuation_schedule.csv", item)
        dump(case / "taskB_action_audit.json", audit)
        item.update(audit=audit, case=str(case), config=str(config_path))
        common = ["--schedule", str(case / "input/actuation_schedule.csv"), "--sim", str(sim if item is prefix else prefix_snapshot),
                  "--starccm-path", args.starccm_path, "--region", args.region, "--np", str(args.np),
                  "--scheduler", "manual", "--compute-backend", "gpu", "--gpgpu", f"auto:{args.np}:nomps",
                  "--mpi-driver", "openmpi", "--gpu-qualification", str(qualification),
                  "--use-schedule-time-steps"]
        # 后续分支的真实快照尚未生成，dry-run 不伪造 snapshot hash / preflight manifest。
        _workflow(["ccm", *common, "--manifest-template", str(manifest_path) if item is prefix else "",
                   "--out", str(case / "dry_run"), "--execution-mode", "dry-run"], case / "taskB_prepare.log")
        context = dict(REPO=str(ROOT), CASE=str(case), CCM_PYTHON=sys.executable,
                       SIM=str(sim if item is prefix else prefix_snapshot), GPU_COUNT=str(args.np),
                       QUALIFICATION=str(qualification), STARCCM_BIN=args.starccm_path)
        (case / "command_context.env").write_text("\n".join(f"{key}={shlex.quote(value)}" for key, value in context.items())
            + "\nCOMMON=(" + shlex.join([*common, "--manifest-template", str(manifest_path)]) + ")\n")
        (case / "COMMANDS.md").write_text(_case_commands(case, item))
        (case / "AGENT_HANDOFF.md").write_text(f"# Task B 交接\n- 用户授权：配置生成、逐行检查、dry-run；由用户启动 CFD。\n"
            f"- 状态：已准备，未启动；{item['status']}。\n- 模板：{sim}；SHA-256：{template_hash}。\n"
            f"- 机器/仓库：Pro5000（chen-csu）/{ROOT}；commit：{_git_head()}。\n"
            f"- 配置：{config_path}；区域候选：{args.region}，尚未核验；GPU：{args.np}。\n"
            f"- 步数：{audit['rows']}；绝对物理时间：{item['start']} → {item['end']} s。\n"
            f"- 意图：{item['purpose']}\n- 配对：{', '.join(item['controls']) or '无'}。\n"
            "- 记录：command_context.env、COMMANDS.md、taskB_action_audit.json、dry_run/。\n"
            "- 未确认：新模板模型/区域/初场/报告/流量符号、GPU 资格、0.6 s 稳定性、实际快照哈希和求解预算。\n"
            "- 下一步：先用户核验新模板，再运行共享全关前缀；初场合格后才运行先导四支。\n")
        print(f"[{index + 1}/{len(items)}] {item['id']}: {audit['rows']} rows checked, dry-run prepared", flush=True)
    dump(out / "taskB_conditions.json", items)
    families = [dict(id=f"taskB_{split}_{i:02d}", split=split, initial_state="未分配", independent_origin="未核验",
                     snapshot_sha256=None, all_children_follow_family=True)
                for split, count in (("train", 3), ("development", 2), ("sealed", 2)) for i in range(1, count + 1)]
    dump(out / "taskB_family_split.json", dict(families=families, frozen_score_only="sealed",
         warning="这些是家族名额，尚不是七个独立初态。同一母轨迹的相位或相邻脉冲不得填为独立家族。"))
    budget = _budget(items, args.np)
    dump(out / "taskB_budget.json", budget)
    dump(out / "taskB_preparation_summary.json", dict(prepared=len(items), audited=len(items), dry_runs=len(items),
         solver_started=False, template=str(sim), template_sha256=template_hash, region_status="未核验",
         qualification_status="未核验", actual_star_time_rule="未验证；须用户启动后核验宏与日志", budget=budget,
         rl_ready=False, cfd_replacement_accepted=False))
    (out / "README.md").write_text(_readme(items, budget, out, template_hash))
    inspect_args = ["taskB-inspect", "--sim", str(sim), "--out", str(out / "taskB_inspection_dry_run"),
                    "--starccm-path", args.starccm_path, "--execution-mode", "dry-run"]
    _workflow(inspect_args, out / "taskB_inspection_prepare.log")
    inspect_args[inspect_args.index(str(out / "taskB_inspection_dry_run"))] = str(out / "taskB_inspection_run_trial01")
    inspect_args[-1] = "run"
    inspect_command = shlex.join([sys.executable, str(ROOT / "scripts/workflow.py"), *inspect_args])
    (out / "COMMANDS.md").write_text(f"# Task B 首步命令\n\n以下仅加载模板并导出清单，不推进 CFD、不保存或修改模板；由用户执行。\n\n"
        f"```bash\n{inspect_command}\n```\n\n"
        "将日志中的 SIM_PHYSICAL_TIME / SIM_INITIALIZED / SIM_TIME_STEP / SIM_MODEL / SIM_SOLVER / SIM_REGION / SIM_REPORT 核对后，"
        "再决定是否需要从零初始化、区域和报告映射；用户本人核验新模板 GPU 兼容性。"
        "人工核验底稿与原资格字段不可猜填；本目录没有生成假资格文件。\n\n"
        "共享前缀启动与后续每支命令见对应 Case/COMMANDS.md，使用与当前运行环境匹配的 GPU 资格文件。"
        "先导的四支依次为 taskB_pilot_off、taskB_single_J02_q1p43_w0p1、"
        "taskB_single_J09_q1p43_w0p1、taskB_pair_J02_J09，全部绑定同一个 0.6 s 快照。\n")
    (out / "AGENT_HANDOFF.md").write_text(f"# Task B 总交接\n- 用户授权：准备、接口修复、dry-run；用户启动 CFD。\n"
        f"- 已准备：{len(items)} 份配置及动作、逐行审计、dry-run。未启动 CFD / ROM 训练。\n"
        f"- 根模板：{sim}；SHA-256：{template_hash}。\n- 详情、每动作意图及预算：README.md、taskB_conditions.json。\n"
        "- 家族划分是名额计划，独立初态均待绑定。先导只绑定一个待验证的 0.6 s 快照。\n"
        "- B53 仍拒绝 MULTI_JET_ACTIVE；本次没有解除或绕过，生产采数后需单独实现配对多口数据入口。\n"
        "- 现有 GPU 日志确认规则为空，不能把 dry-run 或正常退出当作 GPU_CONFIRMED。\n"
        "- 当前需要用户核验新模板物理模型、区域、初场和报告；运行环境一致时可沿用已有 GPU 资格文件。\n")
    print(f"Task B preparation complete: {out}")
    return 0


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _workflow(args, log):
    with log.open("a") as f:
        f.write(shlex.join([sys.executable, str(ROOT / "scripts/workflow.py"), *args]) + "\n")
        f.flush()
        subprocess.run([sys.executable, str(ROOT / "scripts/workflow.py"), *args], cwd=ROOT,
                       stdout=f, stderr=subprocess.STDOUT, check=True)


def _case_commands(case, item):
    return f'''# {item['id']}
状态：已准备，未启动。{item['status']}。

{item['purpose']}

先核验 validation.sim 的模型、区域、初场、报告和流量符号，准备与运行环境匹配的 GPU 资格文件。
分支须先有合格的同家族快照（绝对时间 0.6 s），记录快照哈希；不能拿原模板冒充。
候选首喷时间 0.6 s 若不合格，应新建准备目录并整体平移动作及对照。
高流量/非等量/三喷扩批需按总清单的阶段条件放行；下列命令不会自动判断这些科学条件。

加载环境（Bash）：
```bash
cd {shlex.quote(str(case))}
. ./command_context.env
```

仅当以上条件满足，由用户执行；已有任何启动记录应新建 Case：
```bash
if [ ! -f "$QUALIFICATION" ] || [ ! -f "$SIM" ]; then
  printf '缺少 GPU 资格文件或同家族快照，未启动。\\n'
elif [ -e "$CASE/launcher.pid" ] || [ -e "$CASE/run_console.log" ] || [ -e "$CASE/raw_star" ]; then
  printf '已有启动记录，请新建 Case，未启动。\\n'
else
  nohup "$CCM_PYTHON" -u "$REPO/scripts/workflow.py" ccm "${{COMMON[@]}}" \\
    --out "$CASE/raw_star" --execution-mode run < /dev/null > "$CASE/run_console.log" 2>&1 &
  printf '%s\\n' "$!" > "$CASE/launcher.pid"
fi
```

一次快照、实时监控、两类日志、PID（在已加载上下文的 Bash）：
```bash
COLUMNS=4096 "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE" --once
COLUMNS=4096 "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE" --interval 1
tail -n 40 -f "$CASE/run_console.log"
tail -n 40 -f "$CASE/raw_star/starccm_flow_control.log"
ps -p "$(cat "$CASE/launcher.pid")" -o pid=,ppid=,etime=,stat=,comm=
```

详细状态会更新清单：
```bash
"$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-status --out "$CASE/raw_star" --tail 20
```

宏与日志必须证明：0→0.5 s 为 10,000 步；下一步 0.5001 s，之后 dt=0.0001 s。
分支从 0.6 s 快照的绝对时间继续。CSV 为 STAR 实际时间读回，失配会停止。
未运行前没有 PID、日志、实际流量、六区升力或质量报告。
'''


def _budget(items, cards):
    groups = {}
    for x in items:
        g = groups.setdefault(x["batch"], dict(conditions=0, branch_time_s=0.0, solver_steps=0))
        g["conditions"] += 1
        g["branch_time_s"] = round(g["branch_time_s"] + x["audit"]["duration_s"], 10)
        g["solver_steps"] += x["audit"]["rows"]
    pilot_names = {"taskB_pilot_off", single_id(2, 1.43), single_id(9, 1.43), "taskB_pair_J02_J09"}
    pilot = [x for x in items if x["id"] in pilot_names or x["batch"] == "prefix"]
    core = [x for x in items if x["batch"] in {"single_amplitude", "single_width", "pairs_first", "pairs_remaining", "switching", "periodic_low", "periodic_high_expansion", "reference"}]
    return dict(by_batch=groups,
                pilot=dict(branches=4, prefix_count=1, physical_time_s=round(sum(x["audit"]["duration_s"] for x in pilot), 9),
                           solver_steps=sum(x["audit"]["rows"] for x in pilot)),
                core_per_family=dict(branches=len(core), branch_time_s=round(sum(x["audit"]["duration_s"] for x in core), 9),
                                     solver_steps=sum(x["audit"]["rows"] for x in core)),
                seven_family_core=dict(branches=7 * len(core), prefix_count=7,
                    physical_time_s=round(7 * (0.6 + sum(x["audit"]["duration_s"] for x in core)), 9),
                    solver_steps=7 * (11000 + sum(x["audit"]["rows"] for x in core))),
                note="七家族按各自 0→0.6 s 独立前缀计一次。额外建立独立初态的成本未定；pilot_off 额外 0.4 s/4000 步，不能冒充长参考未跑的部分。",
                measured_seconds_per_step=None, estimated_card_hours=None, gpu_count=cards,
                card_hour_formula=f"solver_steps * 实测秒每步 * {cards} / 3600；另加加载、快照保存与独立初态准备成本")


def _readme(items, budget, out, digest):
    text = f'''# Task B 动作与执行准备

状态：全部动作已生成并逐行核验、完成离线 dry-run；未启动 CFD，未生成新训练数据或训练结果。
新模板：validation.sim；SHA-256：{digest}。
区域“区域”仅为候选；新模板人工物理核验待完成，GPU 启动可沿用同一运行环境的资格文件。

## 时间、分叉与数据

全关前缀 0→0.5 s 使用 0.00005 s/10,000 步；0.5→0.6 s 使用 0.0001 s/1,000 步。
0.6 s 为待流场检查的首喷候选。先导四支必须加载同一个前缀结果快照，物理时间保持绝对值。
所有脉冲尾部至少全关 0.3 s。顺序切换 gap=0 表示前口关断与后口开启同一边沿，无重叠喷气。
每个 case 有 taskB_actions.yaml、24 路完整命令 CSV、独立逐行审计、宏、运行计划、上下文、命令与交接。
真实流量、六区升力、实际时间规则、快照哈希、质量报告均须运行后核验，dry-run 不能替代。
已有 B53 会拒绝 MULTI_JET_ACTIVE，未解除；被拒绝的数据不进入训练。

## 建议执行顺序

1. 用户核验新模板模型/区域/初场/报告与 GPU 资格，先跑 taskB_prefix。
2. 检查初始化和流场，再执行 taskB_pilot_off、J02 单喷、J09 单喷、J02+J09 四支。
3. 验通流量符号与回零、所有口整理、配对参考及时间一致性后，开展单喷四档/脉宽和首批六对。
4. 补足15对、顺序切换及低两档周期；高两档周期按实测预算扩批。
5. 开发集选两对非等量双喷，复用对应同快照单喷；中间档位按开发曲率加密；三喷须用户许可。

## 各动作意图与清单

所有时间为绝对秒；单喷/双喷在0.6 s开启。表中档位为每口 kg/s。
参考关联与精确全部边沿见 taskB_conditions.json 及各 taskB_actions.yaml。

| 动作 | 批次/状态 | 意图 | 步数 | 命令耗气 kg |
|---|---|---|---:|---:|
'''
    for x in items:
        text += f"| [{x['id']}]({x['id']}/taskB_actions.yaml) | {x['batch']} / {x['status']} | {x['purpose']} | {x['audit']['rows']} | {x['audit']['commanded_gas_kg']:g} |\n"
    text += "\n## 成本与家族划分\n\n```json\n" + json.dumps(budget, ensure_ascii=False, indent=2) + "\n```\n\n"
    text += '''3训练、2开发、2封存为七个待绑定家族，不能把同母轨迹不同相位当独立初态。
家族及全部子分支一起划分，参考也属于同家族；封存集只做最终计分，历史验证仅回归对照。
先导四分支与基础单喷/双喷已复用同一配置，不重复计为新激励条件。
每家族基础条件为36单喷+15双喷+12切换+12周期=75；另1长参考。
非等量候选共30，最终仅选2对×2分配=4；对应单喷已在四档条件内。
中间档候选1.0725、1.7875、2.5025 kg/s，每档6口：全选额外18支、7.2 s、72,000步/家族。
三喷2支额外0.8 s、8,000步/家族；均未放行。
卡时待实测，旧模板速度不能作为新模板的实测预计值。

## 后续模型比较约定

采数合格后再比较线性ARX、正则化双口交互、紧凑因果TCN残差和现有概率集成。
现有概率网络按1260→300→300→300→12，每成员562,512参数、五成员2,812,560；不预先扩容。
以训练学习曲线和独立开发误差定模型；六区0.1/0.4 s自由滚动RMSE、方向、峰值、最差区、
逐时刻交互残差、时延、概率区间覆盖率均需报告；正式独立验收阈值尚未冻结，不事后用封存分数定阈值。
rl_ready=false；cfd_replacement_accepted=false。
'''
    return text
