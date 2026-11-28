import json

import pytest

from flow_control.adapters.starccm_runner import _read_schedule, build_flow_control_macro
from flow_control.cli.taskb_prepare import timeline
from flow_control.cli.taskb_record_exit import main
from flow_control.generator.schedule_generator import generate_from_mapping


@pytest.mark.parametrize("interval", [-1, float("nan"), float("inf"), 0.000075])
def test_checkpoint_interval_rejects_invalid_or_misaligned_steps(tmp_path, interval):
    generate_from_mapping(timeline(0,0.6,[]),output_dir=tmp_path)
    windows=_read_schedule(tmp_path/'input/actuation_schedule.csv')
    with pytest.raises(ValueError,match='checkpoint interval'):
        build_flow_control_macro(windows,region_name='区域',time_step=None,use_schedule_time_steps=True,
            checkpoint_interval=interval,report_names=('fc_load_S1L',),strict_boundaries=True,result_sim_path=tmp_path/'result.sim')


def test_checkpoints_preserve_absolute_time_and_write_index_after_save(tmp_path):
    generate_from_mapping(timeline(0.2,0.6,[]),output_dir=tmp_path)
    windows=_read_schedule(tmp_path/'input/actuation_schedule.csv')
    macro=build_flow_control_macro(windows,region_name='区域',time_step=None,use_schedule_time_steps=True,
        checkpoint_interval=0.1,report_names=('fc_load_S1L',),strict_boundaries=True,result_sim_path=tmp_path/'result.sim')
    assert 'CHECKPOINT_INTERVAL = 0.1' in macro
    assert 'schedule.tStart[0]' in macro
    assert macro.index('sim.saveState(normalizeStarPath(checkpoint.getAbsolutePath()))') < macro.index('new FileWriter(index, true)')
    assert 'savedCheckpoints.size() > 2' in macro
    assert 'sim.getSolution().clearSolution' not in macro


def test_exit_record_stores_service_signal_without_editing_gpu(tmp_path,monkeypatch):
    raw=tmp_path/'raw_star';raw.mkdir()
    path=raw/'gpu_execution.json';path.write_text(json.dumps(dict(state='RUNNING')))
    original=path.read_bytes()
    (raw/'timeseries.csv').write_text('physical_time\n0.1\n')
    monkeypatch.setenv('SERVICE_RESULT','signal')
    monkeypatch.setenv('EXIT_CODE','killed')
    monkeypatch.setenv('EXIT_STATUS','KILL')
    assert main(['--case',str(tmp_path),'--unit','taskB-test.service'])==0
    result=json.loads((tmp_path/'taskB_process_exit.json').read_text())
    assert result['service_result']=='signal' and result['exit_status']=='KILL'
    assert result['last_physical_time']=='0.1'
    assert path.read_bytes()==original
