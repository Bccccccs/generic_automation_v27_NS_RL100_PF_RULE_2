import csv
import json

import pytest

from flow_control.cli.taskb_prepare import conditions
from flow_control.cli.taskb_sequence import ordered_cases, gate_passed, validate_raw, check_live_row, stop_solver_tree, PILOT


def test_sequence_deduplicates_pilot_and_defers_unselected_extensions():
    ordered = ordered_cases(conditions())
    assert len(ordered) == 77
    assert [x["id"] for x in ordered[:4]] == list(PILOT)
    assert ordered[4]["id"] == "taskB_reference_long"
    assert len({x["id"] for x in ordered}) == 77
    assert not {"asymmetric_candidates", "midpoint_candidates", "triple_conditional"} & {x["batch"] for x in ordered}
    assert all(x["batch"] == "periodic_high_expansion" for x in ordered[-6:])


def test_flow_review_requires_exact_snapshot_and_recorded_evidence(tmp_path):
    path = tmp_path / "review.json"
    assert not gate_passed(path, "abc")
    path.write_text(json.dumps(dict(passed=True, snapshot_sha256="abc", reviewer="Codex", evidence="forces.csv")))
    assert gate_passed(path, "abc")
    assert not gate_passed(path, "different")
    path.write_text(json.dumps(dict(passed=True, snapshot_sha256="abc")))
    assert not gate_passed(path, "abc")


def _case(tmp_path):
    raw = tmp_path / "raw_star"
    raw.mkdir()
    inp = tmp_path / "input"
    inp.mkdir()
    (raw / "flow_control_result.sim").write_bytes(b"snapshot")
    (raw / "gpu_execution.json").write_text(json.dumps(dict(state="FAILED",star_return_code=0,
        failure_code="GPU_EXECUTION_UNCONFIRMED")))
    schedule = dict(t_start="0.6",t_end="0.6001",**{f"cmd_massflow_{j:02d}":0 for j in range(1,25)})
    schedule['cmd_massflow_02']=1.43
    row = dict(physical_time="0.6001", solver_dt_s="0.0001", **schedule,
        **{f"actual_massflow_{j:02d}":0 for j in range(1,25)},
        **{f"fc_load_{z}":100 for z in ("S1L","S1R","S2L","S2R","S3L","S3R")})
    row['actual_massflow_02']=-1.43
    for path, item in ((inp / "actuation_schedule.csv",schedule),(raw / "timeseries.csv",row)):
        with path.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(item));writer.writeheader();writer.writerow(item)
    return raw


def test_integrity_preserves_unknown_gpu_but_checks_flow_and_time(tmp_path):
    raw=_case(tmp_path)
    before=(raw/'gpu_execution.json').read_bytes()
    result=validate_raw(tmp_path,1,0.6001)
    assert result['cfd_integrity_passed'] and not result['actual_gpu_execution_confirmed']
    assert (raw/'gpu_execution.json').read_bytes()==before
    path=raw/'timeseries.csv'
    path.write_text(path.read_text().replace('-1.43','-1.40'))
    with pytest.raises(ValueError,match='actual mass flow mismatch'):
        validate_raw(tmp_path,1,0.6001)


def test_real_star_failure_cannot_be_treated_as_gpu_unknown(tmp_path):
    raw=_case(tmp_path)
    (raw/'gpu_execution.json').write_text(json.dumps(dict(state='FAILED',star_return_code=1,
        failure_code='STAR_NONZERO_EXIT')))
    with pytest.raises(ValueError,match='STAR did not exit'):
        validate_raw(tmp_path,1,0.6001)


def test_live_watchdog_rejects_non_finite_forces(tmp_path):
    raw=_case(tmp_path)
    check_live_row(tmp_path)
    path=raw/'timeseries.csv'
    path.write_text(path.read_text().replace(',100', ',nan', 1))
    with pytest.raises(ValueError,match='non-finite'):
        check_live_row(tmp_path)


def test_cleanup_does_not_interrupt_launcher_after_star_has_returned(tmp_path,monkeypatch):
    import os
    from pathlib import Path
    raw=_case(tmp_path)
    (raw/'gpu_execution.json').write_text(json.dumps(dict(state='FAILED',star_return_code=1,failure_code='STAR_NONZERO_EXIT')))
    (tmp_path/'launcher.pid').write_text(str(os.getpid()))
    original=Path.read_bytes
    monkeypatch.setattr(Path,'read_bytes',lambda path: str(tmp_path).encode() if str(path).startswith('/proc/') else original(path))
    def forbidden(*args,**kwargs):
        pytest.fail('cleanup must not send signals or enumerate processes after STAR returned')
    monkeypatch.setattr('subprocess.check_output',forbidden)
    monkeypatch.setattr('os.kill',forbidden)
    stop_solver_tree(tmp_path)


def test_organize_cli_preserves_explicit_manifest(tmp_path,monkeypatch):
    import yaml
    from flow_control.cli import organize_outputs
    path=tmp_path/'manifest.yaml'
    manifest={'star':{'sim_file':'validation.sim'},'surface_properties':{'source':'actual STAR inspection'}}
    path.write_text(yaml.safe_dump(manifest))
    captured={}
    def organize(**kwargs):
        captured.update(kwargs)
        return dict(case_dir=tmp_path,timeseries_path=tmp_path,schedule_path=tmp_path,
                    raw_star_dir=tmp_path,sample_ownership='embedded',quality_report_path=tmp_path)
    monkeypatch.setattr(organize_outputs,'organize_ccm_outputs',organize)
    assert organize_outputs.main(['--input-dir',str(tmp_path),'--star-output-dir',str(tmp_path),
        '--output-dir',str(tmp_path),'--manifest',str(path)])==0
    assert captured['manifest']==manifest
