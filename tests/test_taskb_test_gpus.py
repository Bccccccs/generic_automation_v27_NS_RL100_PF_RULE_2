import csv
import json

import pytest

from flow_control.cli.taskb_test_gpus import require_idle, assess_case, kernel_events_between


def test_diagnostic_blocks_busy_gpus_even_if_general_preflight_allows_override(monkeypatch):
    monkeypatch.setattr('flow_control.cli.taskb_test_gpus.apps',lambda:[['GPU-a','42','star-ccm+','16000 MiB']])
    with pytest.raises(RuntimeError,match='requires both GPUs free'):
        require_idle()


def _prepare_case(tmp_path):
    raw=tmp_path/'raw_star';raw.mkdir()
    (raw/'gpu_execution.json').write_text(json.dumps(dict(state='FAILED',failure_code='GPU_EXECUTION_UNCONFIRMED',star_return_code=0)))
    (raw/'flow_control_result.sim').write_bytes(b'snapshot')
    fields=['physical_time','solver_dt_s',*[f'{p}_{j:02d}' for p in ('cmd_massflow','actual_massflow') for j in range(1,25)],
            *[f'fc_load_{z}' for z in ('S1L','S1R','S2L','S2R','S3L','S3R')]]
    with (raw/'timeseries.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i in range(1200):
            row=dict.fromkeys(fields,0);row.update(physical_time=(i+1)*0.00005,solver_dt_s=0.00005);writer.writerow(row)
    return raw


def test_short_diagnostic_requires_actual_selected_physical_gpu(tmp_path):
    raw=_prepare_case(tmp_path)
    before=(raw/'gpu_execution.json').read_bytes()
    assert assess_case(tmp_path,'GPU-1',{'GPU-1'},1)['diagnostic_passed']
    assert not assess_case(tmp_path,'GPU-1',{'GPU-0'},1)['diagnostic_passed']
    assert (raw/'gpu_execution.json').read_bytes()==before


def test_short_diagnostic_rejects_real_star_failure(tmp_path):
    raw=_prepare_case(tmp_path)
    (raw/'gpu_execution.json').write_text(json.dumps(dict(state='FAILED',failure_code='STAR_NONZERO_EXIT',star_return_code=1)))
    assert not assess_case(tmp_path,'GPU-1',{'GPU-1'},1)['diagnostic_passed']


def test_xid_correlation_uses_only_this_case_time_window(tmp_path):
    path=tmp_path/'kernel.log'
    path.write_text('2026-11-08T10:27:56+0800 host kernel: NVRM: Xid (PCI:0000:81:00): 8\n'
                    '2026-11-08T11:01:00+0800 host kernel: NVRM: Xid (PCI:0000:c1:00): 8\n')
    events=kernel_events_between(path,'2026-11-08T11:00:00+08:00','2026-11-08T11:02:00+08:00')
    assert len(events)==1 and 'c1:00' in events[0]
