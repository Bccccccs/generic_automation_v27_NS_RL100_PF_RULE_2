import csv
from pathlib import Path
import pytest
from flow_control.cli.taskb_collect import latest_checkpoint, merge_rows, ready


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def make(case, start, end, value=1):
    cmd=dict(t_start=start,t_end=end,**{f'cmd_massflow_{j:02d}':0 for j in range(1,25)})
    row=dict(physical_time=end,solver_dt_s=end-start,**{f'cmd_massflow_{j:02d}':0 for j in range(1,25)},
             **{f'actual_massflow_{j:02d}':0 for j in range(1,25)},
             **{f'fc_load_{z}':value for z in ('S1L','S1R','S2L','S2R','S3L','S3R')})
    write(case/'input/actuation_schedule.csv',[cmd]);write(case/'raw_star/timeseries.csv',[row])
    return cmd,row


def test_merge_prefers_resumed_segment_and_rejects_gap(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b'
    c1,r1=make(a,0,.1);c2,r2=make(b,.1,.2,2)
    write(a/'input/actuation_schedule.csv',[c1,c2])
    target=tmp_path/'result.csv'
    with pytest.raises(ValueError,match='缺步'):
        merge_rows(a,[a],target)
    report=merge_rows(a,[a,b],target)
    assert report['rows']==2 and report['standard_quality_accepted'] is False
    assert list(csv.DictReader(target.open()))[-1]['fc_load_S1L']=='2'


def test_merge_rejects_bad_flux(tmp_path):
    a=tmp_path/'a';_,r=make(a,0,.1)
    r['actual_massflow_01']=1;write(a/'raw_star/timeseries.csv',[r])
    with pytest.raises(ValueError,match='流量'):
        merge_rows(a,[a],tmp_path/'bad.csv')


def test_checkpoint_requires_completed_index_and_exact_size(tmp_path):
    directory=tmp_path/'raw_star/checkpoints';directory.mkdir(parents=True)
    p=directory/'checkpoint_t_1.000000000.sim'
    with p.open('wb') as f:f.truncate(1_000_001)
    assert latest_checkpoint([tmp_path]) is None
    index=directory/'checkpoint_index.csv'
    write(index,[dict(physical_time=1,file=p.name,size_bytes=1_000_002)])
    assert latest_checkpoint([tmp_path]) is None
    write(index,[dict(physical_time=1,file=p.name,size_bytes=p.stat().st_size)])
    assert latest_checkpoint([tmp_path])[0]==1


def test_busy_gpu_never_starts_even_when_power_matches(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr('subprocess.run',lambda *a,**k:SimpleNamespace(returncode=0,stdout='123\n'))
    assert ready(250)[0] is False


@pytest.mark.parametrize('frequency,cycles',[(2.5,5),(5,10),(10,20)])
def test_shortened_periodic_preserves_levels_frequency_and_recovery(tmp_path,frequency,cycles):
    from flow_control.cli.taskb_prepare import conditions, timeline, audit_schedule
    from flow_control.cli.taskb_revision import shortened
    from flow_control.generator.schedule_generator import generate_from_mapping
    original=next(x for x in conditions() if x.get('frequency_hz')==frequency)
    new=shortened(original)
    assert original['cycles']==cycles*2
    assert new['cycles']==cycles and len(new['events'])==cycles
    assert new['end']==pytest.approx(2.9)
    assert new['events'][-1][1] <= new['end']-.3
    assert new['events'][0][2][11]==float(next(iter(original['events'][0][2].values())))
    generate_from_mapping(timeline(new['start'],new['end'],new['events']),output_dir=tmp_path)
    result=audit_schedule(tmp_path/'input/actuation_schedule.csv',new)
    assert result['passed'] and result['rows']==23000


def test_handoff_ignores_zombies_and_pid_reuse(monkeypatch):
    from flow_control.cli.taskb_collect import same_live_process
    monkeypatch.setattr('flow_control.cli.taskb_collect.process_identity',lambda p:dict(start_ticks='123',state='Z'))
    assert not same_live_process(1,'123')
    monkeypatch.setattr('flow_control.cli.taskb_collect.process_identity',lambda p:dict(start_ticks='124',state='S'))
    assert not same_live_process(1,'123')


def test_handoff_pauses_dispatcher_without_signalling_solver(tmp_path,monkeypatch):
    import json,signal
    from flow_control.cli import taskb_collect as collect
    path=tmp_path/'handoff.json'
    path.write_text(json.dumps(dict(collector_pid=10,solver_launcher_pid=20,
        collector_start_ticks='100',solver_start_ticks='200',previous_out=str(tmp_path),current_case=str(tmp_path/'case'))))
    parent_checks=iter([True,True,False])
    child_checks=iter([True,False])
    monkeypatch.setattr(collect,'same_live_process',lambda p,t:next(parent_checks if p==10 else child_checks))
    monkeypatch.setattr(Path,'read_bytes',lambda p:('taskB-collect '+str(tmp_path)).encode())
    monkeypatch.setattr(collect,'dump',lambda *a:None)
    monkeypatch.setattr(collect,'complete',lambda p:dict(rows=1))
    monkeypatch.setattr('time.sleep',lambda n:None)
    calls=[]
    monkeypatch.setattr('os.kill',lambda pid,sig:calls.append((pid,sig)))
    collect.wait_handoff(path,tmp_path)
    assert calls==[(10,signal.SIGSTOP),(10,signal.SIGTERM),(10,signal.SIGCONT)]


def test_recovery_requires_actual_failed_star_and_known_signature(tmp_path):
    import json
    from flow_control.cli.taskb_collect import retryable_failure
    raw=tmp_path/'raw_star';raw.mkdir()
    (raw/'starccm_flow_control.log').write_text('AMGX ERROR: Thrust failure.')
    evidence=raw/'gpu_execution.json'
    evidence.write_text(json.dumps(dict(failure_code='STAR_NONZERO_EXIT',star_return_code=1)))
    assert retryable_failure(tmp_path)
    evidence.write_text(json.dumps(dict(failure_code='PREFLIGHT_BLOCKED',star_return_code=1)))
    assert not retryable_failure(tmp_path)
    evidence.write_text(json.dumps(dict(failure_code='STAR_NONZERO_EXIT',star_return_code=-2)))
    assert not retryable_failure(tmp_path)


@pytest.mark.parametrize('retries,total,no_progress,enabled,expected',[
    (0,0,0,True,True),(5,0,0,True,False),(0,20,0,True,False),
    (0,0,2,True,False),(0,0,0,False,False)])
def test_auto_recovery_caps_and_default_off(monkeypatch,retries,total,no_progress,enabled,expected):
    from types import SimpleNamespace
    from flow_control.cli import taskb_collect as c
    monkeypatch.setattr(c,'retryable_failure',lambda p:True)
    args=SimpleNamespace(auto_recover=enabled,max_retries=5,max_total_retries=20,max_no_progress=2)
    assert c.recovery_allowed(Path('/unused'),retries,total,no_progress,args)==expected


def test_waiter_does_not_restart_manual_stop(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from flow_control.cli.taskb_collect import wait_previous_unit
    (tmp_path/'collection_state.json').write_text(json.dumps(dict(stage='STOPPED',error='用户停止')))
    monkeypatch.setattr('subprocess.run',lambda *a,**k:SimpleNamespace(stdout='LoadState=loaded\nActiveState=failed\nResult=exit-code\n'))
    with pytest.raises(RuntimeError,match='人工停止'):
        wait_previous_unit('example.service',tmp_path,tmp_path)


@pytest.mark.parametrize('code,error,communicator,expected', [
    (32, '702: cudaErrorLaunchTimeout', 'AmgX_default_comm', True),
    (32, '700: cudaErrorIllegalAddress', 'AmgX_default_comm', False),
    (32, '702: cudaErrorLaunchTimeout', 'MPI_COMM_WORLD', False),
    (1, '702: cudaErrorLaunchTimeout', 'AmgX_default_comm', False),
])
def test_cuda_timeout_recovery_matches_observed_signature(tmp_path, code, error, communicator, expected):
    import json
    from flow_control.cli.taskb_collect import retryable_failure

    raw = tmp_path / 'raw_star'
    raw.mkdir()
    (raw / 'gpu_execution.json').write_text(json.dumps({
        'failure_code': 'STAR_NONZERO_EXIT', 'star_return_code': code,
    }))
    (raw / 'starccm_flow_control.log').write_text(
        f'GPU device call resulted in error {error}, the launch timed out\n'
        f'MPI_ABORT was invoked on rank 1 in communicator {communicator}\n'
    )
    assert retryable_failure(tmp_path) is expected


@pytest.mark.parametrize('communicator,mpi_code,client_error,after_abort,expected', [
    ('AmgX_default_comm', 1, 'missing_properties', True, True),
    ('AmgX_default_comm', 1, 'broken_pipe', True, True),
    ('AmgX_default_comm', 1, 'other', True, False),
    ('AmgX_default_comm', 1, 'broken_pipe', False, False),
    ('AmgX_default_comm', 2, 'broken_pipe', True, False),
    ('MPI_COMM_WORLD', 1, 'missing_properties', True, False),
])
def test_recovery_for_observed_amgx_abort_and_java_error(
    tmp_path, communicator, mpi_code, client_error, after_abort, expected,
):
    import json
    from flow_control.cli.taskb_collect import retryable_failure

    raw = tmp_path / 'raw_star'
    raw.mkdir()
    (raw / 'gpu_execution.json').write_text(json.dumps({
        'failure_code': 'STAR_NONZERO_EXIT', 'star_return_code': 1,
    }))
    abort = (
        f'MPI_ABORT was invoked on rank 1 in communicator {communicator}\n'
        f'  Proc: [[19635,1],1]\n  Errorcode: {mpi_code}\n'
    )
    error = {
        'missing_properties': 'java.lang.NullPointerException: Cannot invoke '
        '"star.base.neo.NeoProperty.getDouble(String)" because the return value of '
        '"star.base.neo.ClientServerObject.getProperties()" is null\n',
        'broken_pipe': 'error: java.net.SocketException: Broken pipe\n',
        'other': 'java.lang.NullPointerException: unrelated error\n',
    }[client_error]
    (raw / 'starccm_flow_control.log').write_text(abort + error if after_abort else error + abort)

    assert retryable_failure(tmp_path) is expected


def test_parallel_organize_only_reuses_passed_case_and_reports_failed_case(tmp_path):
    import json
    import yaml
    from flow_control.cli.taskb_collect import main

    batch = tmp_path / 'batch'
    batch.mkdir()
    original = batch / 'completed'
    missing = batch / 'missing'
    prior = tmp_path / 'previous'
    package = prior / 'collected' / original.name
    (package / 'standard/processed').mkdir(parents=True)
    (package / 'merged_raw').mkdir()
    for path in ('merged_raw/timeseries.csv', 'standard/processed/timeseries.csv'):
        (package / path).write_text('physical_time\n1.0\n')
    (package / 'integrity.json').write_text(json.dumps({'raw_integrity_passed': True, 'rows': 1}))
    (package / 'packaging_result.json').write_text(json.dumps({'command_return_codes': [0, 0]}))
    (package / 'standard/quality_report.json').write_text(json.dumps({
        'num_timeseries_rows': 1, 'run_success_flag': True,
    }))
    (package / 'packaging_manifest.yaml').write_text(yaml.safe_dump({
        'taskB_collection': {'original_case': str(original)},
    }))
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'cases': [
        {'case': str(path), 'audit': {'rows': 1}} for path in (original, missing)
    ]}))
    out = tmp_path / 'out'

    assert main(['--batch', str(batch), '--plan', str(plan), '--out', str(out),
                 '--organize-only', '--previous-out', str(prior), '--organize-workers', '2']) == 1

    reused = out / 'collected' / original.name
    assert reused.is_symlink() and reused.resolve() == package
    state = json.loads((out / 'collection_state.json').read_text())
    assert state['stage'] == 'COLLECTION_QUALITY_FAILED'
    assert (state['passed'], state['reused'], state['failed']) == (1, 1, 1)
    assert set(json.loads((out / 'organization_failures.json').read_text())) == {missing.name}
    assert not (out / 'cases').exists()


def test_collector_cleans_up_after_interrupted_wait(tmp_path, monkeypatch):
    import json
    import signal
    from flow_control.cli import taskb_collect as collect

    batch = tmp_path / 'batch'
    batch.mkdir()
    out = tmp_path / 'out'
    original = batch / 'case'
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'cases': [{'case': str(original)}]}))
    handlers = {}
    events = []
    waiting = False
    monkeypatch.setattr(collect.signal, 'signal', lambda sig, handler: handlers.__setitem__(sig, handler))
    monkeypatch.setattr(collect.os, 'killpg', lambda pid, sig: events.append(sig))
    monkeypatch.setattr(collect, 'ready', lambda power: (True, ''))
    monkeypatch.setattr(collect, 'complete', lambda case: None)
    monkeypatch.setattr(collect, 'latest_checkpoint', lambda cases: None)
    monkeypatch.setattr(collect, 'schedule', lambda path: ([], [{'t_start': '0.6'}]))

    def prepare(original, available, dest):
        dest.mkdir(parents=True)
        return ['test-solver']

    class Child:
        pid = 1234

        def poll(self):
            assert not waiting
            return None

        def wait(self, timeout=None):
            nonlocal waiting
            if timeout is not None:
                assert not waiting
                events.append('reaped')
                return 0
            waiting = True
            try:
                handlers[signal.SIGTERM](signal.SIGTERM, None)
            finally:
                waiting = False
                events.append('unwound')

    monkeypatch.setattr(collect, 'prepare_segment', prepare)
    monkeypatch.setattr(collect.subprocess, 'Popen', lambda *args, **kwargs: Child())
    assert collect.main(['--batch', str(batch), '--plan', str(plan), '--out', str(out), '--execute']) == 1
    assert events == ['unwound', signal.SIGINT, 'reaped']
    assert json.loads((out / 'collection_state.json').read_text())['error'] == '用户停止'
