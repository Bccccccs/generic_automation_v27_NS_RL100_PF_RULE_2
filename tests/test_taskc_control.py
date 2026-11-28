import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from flow_control.taskc.metrics import statistics, FORCES
from flow_control.taskc.environment import LinearROM, Reference, ROMEnvironment, validate_config
from flow_control.taskc.data_contract import load_pair, validate_registry
from flow_control.cli.taskc_smoke import main

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / 'configs/taskc/software_smoke.json').read_text())


def environment(reference=None, c=None):
    m = LinearROM([np.eye(6)*.5], [np.eye(6), np.eye(6)*.1], np.zeros(6), .01)
    ref = reference or Reference([0, 1], np.zeros((2, 6)), max_gap_s=1)
    e = ROMEnvironment(m, ref, c or config())
    e.reset(seed=3, output_history=np.zeros((1, 6)), input_history=np.zeros((2, 6)))
    return e


def test_constant_and_translation_rms():
    y = np.arange(18).reshape(3, 6)
    args = ([0, 1, 2], [1, 2, 3])
    a = statistics(*args, y, (0, 3))
    b = statistics(*args, y+100, (0, 3))
    assert b['six_report_sum']['mean'] - a['six_report_sum']['mean'] == pytest.approx(600)
    assert b['six_report_sum']['rms'] == pytest.approx(a['six_report_sum']['rms'])
    assert statistics(*args, np.full((3, 6), 3), (0, 3))['six_report_sum']['rms'] == 0


def test_segmented_time_weighting_and_clipped_window():
    y = np.zeros((2, 6)); y[:, 0] = [0, 4]
    r = statistics([0, 1], [1, 4], y, (0, 4))['six_report_sum']
    assert r['mean'] == 3
    assert r['rms'] == pytest.approx(np.sqrt(3))
    assert statistics([0, 1], [1, 4], y, (.5, 1.5))['six_report_sum']['mean'] == 2


def test_region_cancellation_is_visible():
    y = np.zeros((2, 6)); y[:, 0] = [-1, 1]; y[:, 1] = [1, -1]
    r = statistics([0, 1], [1, 2], y, (0, 2))
    assert r['six_report_sum']['rms'] == 0
    assert r['regions']['Fz_S1L']['rms'] == 1


@pytest.mark.parametrize('start,end,window', [([0, 2], [1, 3], (0, 3)), ([0], [1], (0, 2)), ([0], [0], (0, 1))])
def test_stats_invalid_coverage(start, end, window):
    with pytest.raises(ValueError): statistics(start, end, np.zeros((len(start), 6)), window)


def test_causal_future_reference_and_action_hold():
    t = np.arange(101)*.01
    f = np.zeros((101, 6)); future = f.copy(); future[t > .1] = 1000
    a, b = environment(Reference(t, f, max_gap_s=.01)), environment(Reference(t, future, max_gap_s=.01))
    for _ in range(3):
        oa, ra, *_ = a.step([.5, 0, 0, 0, 0, 0])
        ob, rb, *_ = b.step([.5, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(oa, ob); assert ra == rb
    assert len(a.logs) == 6
    assert all(row['actual'] == [.5, 0, 0, 0, 0, 0] for row in a.logs)
    assert a.logs[0]['delta'][0] == .5
    assert a.logs[1]['delta'][0] == pytest.approx(.8)


def test_reset_history_reproducibility():
    e = environment()
    actions = [[.5, 0, 0, 0, 0, 0], [0]*6, [0, .5, 0, 0, 0, 0]]
    for a in actions: e.step(a)
    before = copy.deepcopy(e.logs)
    e.reset(seed=3, output_history=np.zeros((1, 6)), input_history=np.zeros((2, 6)))
    assert e.logs == [] and e.index == 0
    for a in actions: e.step(a)
    assert e.logs == before


@pytest.mark.parametrize('action', [[-1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [.5, .5, 0, 0, 0, 0], [float('nan')]*6, [0]*24])
def test_action_boundaries(action):
    e = environment()
    with pytest.raises(ValueError): e.step(action)
    assert not e.logs


def test_combo_and_switch_constraints():
    c = config(); c['max_active'] = 2; c['min_dwell_s'] = .05; c['max_delta'] = .6
    e = environment(c=c)
    with pytest.raises(ValueError): e.step([.5, .5, 0, 0, 0, 0])
    e.step([.5, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError): e.step([0]*6)
    e = environment()
    e.config['max_delta'] = .1
    with pytest.raises(ValueError): e.step([.5, 0, 0, 0, 0, 0])


def test_reward_causal_window_and_episode_end():
    e = environment()
    e.config['L_target'] = 10
    rewards = []
    for i in range(20):
        _, r, done, _, info = e.step([0]*6)
        rewards.append(r)
        assert done == (i == 19)
        if not info['reward_window_ready']: assert r == 0
        else: assert r == -1
    assert rewards[0] == 0 and rewards[-1] == -1
    with pytest.raises(RuntimeError): e.step([0]*6)


def test_reference_missing_outside_and_required_history():
    with pytest.raises(ValueError): Reference([0, 1], [[0]*6, [float('nan')]*6], max_gap_s=1)
    with pytest.raises(ValueError): Reference([0, 0], np.zeros((2, 6)), max_gap_s=1)
    with pytest.raises(ValueError): environment(Reference([0, .1], np.zeros((2, 6)), max_gap_s=.1))
    e = environment()
    with pytest.raises(ValueError): e.reference.at(-.01)
    with pytest.raises(ValueError): e.reset()


@pytest.mark.parametrize('key,value', [('rom_dt_s', 0), ('control_dt_s', .015), ('mean_scale_N', float('nan')), ('max_active', 0), ('target_kind', 'invented'), ('gas_weight', -1), ('actuator_assumption', 'unknown')])
def test_config_validation(key, value):
    c = config(); c[key] = value
    with pytest.raises(ValueError): validate_config(c)


def binding(split='train', id='a'):
    return dict(id=id, split=split, origin_id='root', snapshot_sha256='snap', template_sha256='template', reference_id='ref')


def test_family_leakage_and_unallocated_slots():
    validate_registry([binding(), binding(id='b')])
    with pytest.raises(ValueError): validate_registry([binding(), binding('sealed', 'b')])
    b = binding(); b['origin_id'] = '未分配'
    with pytest.raises(ValueError): validate_registry([b])


def pair(tmp_path):
    import csv
    entries = []
    for name in ('a', 'ref'):
        p = tmp_path / (name+'.csv')
        with p.open('w') as f:
            w = csv.writer(f); w.writerow(['physical_time', *FORCES, *(f'actual_massflow_{i:02d}' for i in range(1, 25))])
            for t in (0, .01, .03):
                flows = [0]*24
                if name == 'a': flows[1] = .5; flows[2] = .5
                w.writerow([t, *([2 if name == 'a' else 1]*6), *flows])
        entries.append(dict(id=name, path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), complete=True,
                            quality_passed=True, max_gap_s=.02, origin_id='root', snapshot_sha256='snap', template_sha256='template'))
    data = dict(registry=[binding()], case=entries[0], reference=entries[1])
    p = tmp_path / 'manifest.json'; p.write_text(json.dumps(data))
    return p, data


def test_multi_jet_actual_pair_segmented_dt(tmp_path):
    p, _ = pair(tmp_path); r = load_pair(p)
    np.testing.assert_array_equal(r['delta'], np.ones((3, 6)))
    np.testing.assert_allclose(r['native_dt'], [.01, .02])
    assert (r['actual'][:, :2] == .5).all()
    assert r['resampling_required_before_fixed_dt_arx']


@pytest.mark.parametrize('change', ['incomplete', 'hash', 'template', 'sealed', 'missing_column', 'reference_short', 'reference_jet'])
def test_pair_rejects_bad_evidence(tmp_path, change):
    p, d = pair(tmp_path)
    if change == 'incomplete': d['case']['complete'] = False; d['case']['path'] = 'nonexistent.csv'
    if change == 'hash': d['case']['sha256'] = 'bad'
    if change == 'template': d['reference']['template_sha256'] = 'other'
    if change == 'sealed': d['registry'][0]['split'] = 'sealed'
    if change in ('missing_column', 'reference_short', 'reference_jet'):
        entry = d['case'] if change == 'missing_column' else d['reference']
        f = tmp_path / entry['path']; lines = f.read_text().splitlines()
        if change == 'missing_column': lines[0] = lines[0].replace('actual_massflow_02', 'cmd_massflow_02')
        if change == 'reference_short': lines = lines[:-1]
        if change == 'reference_jet':
            row = lines[1].split(','); row[8] = '1'; lines[1] = ','.join(row)
        f.write_text('\n'.join(lines)+'\n'); entry['sha256'] = hashlib.sha256(f.read_bytes()).hexdigest()
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError): load_pair(p)


def test_smoke_cli_and_no_overwrite(tmp_path):
    out = tmp_path/'smoke'
    args = ['--config', str(ROOT/'configs/taskc/software_smoke.json'), '--output-dir', str(out)]
    assert main(args) == 0
    r = json.loads((out/'results.json').read_text())
    assert r['evidence'] == 'software_test_synthetic_only' and not r['rl_ready']
    assert set(r['results']) == {'off', 'fixed', 'periodic'}
    logs = json.loads((out/'rollouts.json').read_text())
    for kind, rows in logs.items():
        decisions = [row for row in rows if 'reward' in row]
        for row in decisions:
            assert row['gas_cost'] >= 0 and row['switch_cost'] >= 0
            assert row['reward'] == row['total_reward'] == pytest.approx(
                row['main_reward'] - row['gas_cost'] - row['switch_cost'])
        for key, total in r['episode_reward_totals'][kind].items():
            assert total == pytest.approx(sum(row[key] for row in decisions))
    with pytest.raises(FileExistsError): main(args)


def test_reference_missing_time_gap():
    with pytest.raises(ValueError):
        Reference([0, .01, .04], np.zeros((3, 6)), max_gap_s=.01)


def test_causality_between_reference_samples():
    t = [0, .03, .5]
    a = np.zeros((3, 6)); b = a.copy(); b[1:] = 100
    ea = environment(Reference(t, a, max_gap_s=.5))
    eb = environment(Reference(t, b, max_gap_s=.5))
    oa, ra, *_ = ea.step([0]*6)
    ob, rb, *_ = eb.step([0]*6)
    np.testing.assert_array_equal(oa, ob)
    assert ra == rb
