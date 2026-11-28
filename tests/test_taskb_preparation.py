"""Task B 的科学动作合同、时间边沿及隔离策略。"""

import csv
from collections import Counter
from pathlib import Path

import pytest
import yaml

from flow_control.cli.taskb_prepare import audit_schedule, conditions, timeline, single_id
from flow_control.generator.schedule_generator import generate_from_mapping
from flow_control.adapters.starccm_runner import _read_schedule, _schedule_solver_steps, build_flow_control_macro
from flow_control.adapters.starccm_adapter import FlowControlStarCCMAdapter


def test_prefix_switches_exactly_after_ten_thousand_steps(tmp_path):
    generate_from_mapping(timeline(0, 0.6, []), output_dir=tmp_path)
    path = tmp_path / "input/actuation_schedule.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 11000
    assert float(rows[9999]["t_end"]) == 0.5
    assert float(rows[10000]["t_start"]) == 0.5
    assert float(rows[10000]["t_end"]) == 0.5001
    windows = _read_schedule(path, require_consistent_steps=True)
    assert len(windows) == 2
    assert _schedule_solver_steps(windows, None, use_schedule_time_steps=True) == 11000
    plan = FlowControlStarCCMAdapter().plan_from_schedule_csv(path, use_schedule_time_steps=True)
    run_steps = [command.time_step for command in plan.commands if hasattr(command, "duration")]
    assert run_steps == pytest.approx([0.00005, 0.0001])
    summary = yaml.safe_load((tmp_path / "input/config_summary.yaml").read_text())
    assert summary["solver_time_step_seconds"] is None
    assert summary["use_schedule_time_steps"] is True
    assert summary["mass_flow_rate"] is None


def test_condition_counts_pair_controls_and_periodic_cycles():
    items = conditions()
    counts = Counter(x["batch"] for x in items)
    assert counts == {"pilot": 1, "reference": 1, "single_amplitude": 24, "single_width": 12,
                      "pairs_first": 6, "pairs_remaining": 9, "switching": 12,
                      "periodic_low": 6, "periodic_high_expansion": 6,
                      "asymmetric_candidates": 30, "triple_conditional": 2, "midpoint_candidates": 18}
    lookup = {x["id"]: x for x in items}
    assert len(lookup) == len(items)
    for x in items:
        assert all(name in lookup for name in x["controls"])
        if x["batch"].startswith("periodic"):
            assert len(x["events"]) == x["cycles"] == 4 * x["frequency_hz"]
            assert x["end"] == pytest.approx(4.9)
            assert sum(off - on for on, off, _ in x["events"]) == pytest.approx(2)
        if x["batch"] == "asymmetric_candidates":
            assert sum(x["events"][0][2].values()) == pytest.approx(2.86)
            assert len(x["controls"]) == 3
    assert lookup[single_id(2, 1.43)]["pilot"] is True


@pytest.mark.parametrize("name", [
    "taskB_asymmetric_J02q0p715_J09q2p145",
    "taskB_switch_J02_J09_gap0",
    "taskB_switch_J09_J17_gap0p05",
    "taskB_periodic_J11_f10_q2p86",
])
def test_absolute_restart_actions_pass_independent_row_audit(tmp_path, name):
    item = next(x for x in conditions() if x["id"] == name)
    generate_from_mapping(timeline(item["start"], item["end"], item["events"]), output_dir=tmp_path)
    result = audit_schedule(tmp_path / "input/actuation_schedule.csv", item)
    assert result["passed"]
    assert result["step_counts"]["0.00005"] == 0
    assert result["rows"] == round((item["end"] - 0.6) / 0.0001)
    expected_gas = sum((b - a) * sum(q.values()) for a, b, q in item["events"])
    assert result["commanded_gas_kg"] == pytest.approx(expected_gas)


def test_independent_audit_rejects_corrupted_flow(tmp_path):
    item = next(x for x in conditions() if x["id"] == single_id(2, 1.43))
    generate_from_mapping(timeline(item["start"], item["end"], item["events"]), output_dir=tmp_path)
    path = tmp_path / "input/actuation_schedule.csv"
    path.write_text(path.read_text().replace("1.43", "1.44", 1))
    with pytest.raises(ValueError, match="flow mismatch"):
        audit_schedule(path, item)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -0.1])
def test_timeline_rejects_invalid_massflow(tmp_path, bad):
    config = timeline(0.6, 1.0, [(0.6, 0.7, {2: bad})])
    with pytest.raises(ValueError, match="finite and non-negative"):
        generate_from_mapping(config, output_dir=tmp_path)


def test_mixed_steps_within_window_rejected(tmp_path):
    generate_from_mapping(timeline(0, 0.5001, []), output_dir=tmp_path)
    path = tmp_path / "input/actuation_schedule.csv"
    # 隐去真实步长边沿，伪装成一个窗口。
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["window_id"] = "0"
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="time step changes"):
        _read_schedule(path, require_consistent_steps=True)
    with pytest.raises(ValueError, match="time step changes"):
        FlowControlStarCCMAdapter().plan_from_schedule_csv(path, use_schedule_time_steps=True)


def test_macro_verifies_real_absolute_time_and_step_readback(tmp_path):
    generate_from_mapping(timeline(0, 0.6, []), output_dir=tmp_path)
    windows = _read_schedule(tmp_path / "input/actuation_schedule.csv")
    macro = build_flow_control_macro(windows, output_dir=tmp_path, region_name="区域", time_step=None,
        use_schedule_time_steps=True, report_names=("fc_load_S1L",), strict_boundaries=True,
        result_sim_path=tmp_path / "result.sim")
    assert "static final boolean USE_SCHEDULE_TIME_STEPS = true" in macro
    assert "requirePhysicalTime(sim, schedule.tStart[0])" in macro
    assert "sampleTime = sim.getSolution().getPhysicalTime()" in macro
    assert "STAR time-step readback mismatch" in macro
    assert "Solver time step changes inside window" in macro
    assert "if (!(boundary.getBoundaryType() instanceof MassFlowBoundary))" in macro


def test_readonly_inspection_dryrun_never_starts_star(tmp_path, monkeypatch):
    from flow_control.cli.taskb_inspect import main

    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must never start STAR")

    monkeypatch.setattr("subprocess.run", forbidden)
    sim = tmp_path / "validation.sim"
    sim.write_bytes(b"test template")
    out = tmp_path / "taskB_inspection"
    assert main(["--sim", str(sim), "--out", str(out), "--starccm-path", "/unavailable/starccm+"]) == 0
    macro = (out / "InspectTaskBTemplate.java").read_text()
    assert "SIM_PHYSICAL_TIME" in macro
    assert "getSimulationIterator()" not in macro
    assert "saveState" not in macro
    assert not (out / "run_console.log").exists()
