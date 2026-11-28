"""冻结旧 B54 在历史数据上回放，核对 Task C 转换；不训练、不启动 CFD。"""
import argparse
import csv
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
from flow_control.taskc.b54_adapter import load_b54
from flow_control.taskc.environment import ROMEnvironment, Reference
from flow_control.taskc.metrics import FORCES, JETS, statistics


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'dataset', 'predictions', 'output-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError('回放必须使用不存在的新目录')
    model, payload = load_b54(args.model)
    stride = payload['sample_stride']
    if type(stride) is not int or stride < 1:
        raise ValueError('sample_stride 无效')
    groups, counts = OrderedDict(), {}
    with args.dataset.open() as f:
        for row in csv.DictReader(f):
            key = (row['source_case_id'], row['segment_id'])
            n = counts.get(key, 0); counts[key] = n+1
            if n % stride == 0:
                groups.setdefault(key, []).append(row)
    archived = {}
    with args.predictions.open() as f:
        for r in csv.DictReader(f):
            key = (r['case_id'], r['segment_id'], round(float(r['physical_time']), 6))
            if key in archived:
                raise ValueError('历史预测时间键重复')
            archived[key] = r
    reports, trajectories = [], []
    for key, rows in groups.items():
        times = np.array([float(r['physical_time']) for r in rows])
        if not np.allclose(np.diff(times), model.dt_s, rtol=0, atol=1e-8):
            raise ValueError('片段步长不匹配或有间隙')
        u = np.array([[float(r[f'actual_massflow_{j:02d}']) for j in JETS] for r in rows])
        y = np.array([[float(r[f'delta_{f}']) for f in FORCES] for r in rows])
        actual = np.array([[float(r[f]) for f in FORCES] for r in rows])
        ref = actual-y
        na, nb = len(model.A), len(model.B)
        lag = max(na, nb)
        if len(rows) <= lag:
            raise ValueError('片段不足初始化历史长度')
        n = len(rows)-lag
        # 将离散样本映射至精确 ROM 网格；保存原始绝对时刻，误差容限在上面核验。
        grid = np.arange(n+1)*model.dt_s
        reference = Reference(grid, ref[lag-1:], max_gap_s=model.dt_s+1e-10)
        combinations = sorted({tuple(np.flatnonzero(v > 0)) for v in u if np.any(v > 0)})
        config = dict(rom_dt_s=model.dt_s, control_dt_s=model.dt_s, horizon_s=n*model.dt_s,
            reward_window_s=n*model.dt_s, startup_discard_s=0., mean_scale_N=1., rms_scale_N=1.,
            mean_weight=0., rms_weight=0., gas_weight=0., switch_weight=0.,
            L_target=0., target_kind='software_test', per_jet_max=float(u.max())+1e-8,
            total_max=float(u.sum(axis=1).max())+1e-8, max_delta=float(u.max())+1e-8,
            max_active=6, supported_combinations=[list(x) for x in combinations] or [[0]],
            min_dwell_s=0., actuator_assumption='ideal_tracking')
        env = ROMEnvironment(model, reference, config)
        # 对 y[t] 使用 u[t-1]：step动作是左端点流量，历史从 u[t-2] 开始。
        uh = np.zeros((nb, 6))
        for k in range(nb):
            if lag-2-k >= 0:
                uh[k] = u[lag-2-k]
        env.reset(output_history=y[lag-na:lag][::-1], input_history=uh)
        predicted, expected = [], []
        for t in range(lag, len(rows)):
            env.step(u[t-1])
            prediction = env.y_history[0].copy()
            r = archived[(key[0], key[1], round(times[t], 6))]
            truth_archived = np.array([float(r[f'delta_{f}_truth']) for f in FORCES])
            if not np.allclose(truth_archived, y[t], atol=1e-8, rtol=0):
                raise ValueError('历史预测与数据集真值不匹配')
            expected.append([float(r[f'delta_{f}_rolling']) for f in FORCES])
            predicted.append(prediction)
            trajectories.append(dict(case_id=key[0], segment_id=key[1], physical_time=times[t],
                **{f'delta_{f}_replayed':v for f,v in zip(FORCES,prediction)}))
        predicted, expected = np.array(predicted), np.array(expected)
        error = float(np.max(np.abs(predicted-expected)))
        passed = bool(np.allclose(predicted, expected, atol=1e-6, rtol=1e-10))
        reports.append(dict(case_id=key[0], segment_id=key[1], rows=n,
            historical_prediction_match=passed, max_difference_N=error,
            prediction_rmse_N=dict(zip(FORCES, np.sqrt(np.mean((predicted-y[lag:])**2,axis=0)).tolist())),
            predicted_absolute=env.metrics(),
            actual_absolute=statistics(grid[:-1],grid[1:],actual[lag:],(0,grid[-1])),
            nojet_reference=statistics(grid[:-1],grid[1:],ref[lag:],(0,grid[-1]))))
    if not reports:
        raise ValueError('无可回放片段')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = dict(status='PASSED' if all(r['historical_prediction_match'] for r in reports) else 'FAILED',
        purpose='frozen_old_B54_adapter_replay_only', rl_ready=False, cfd_replacement_accepted=False,
        new_template_validated=False, policy_trained=False, source_files={k:dict(path=str(v.resolve()),sha256=digest(v))
            for k,v in [('model',args.model),('dataset',args.dataset),('predictions',args.predictions)]},
        model=dict(output_lags=len(model.A),input_lags=len(model.B),dt_s=model.dt_s,
                   coefficient_count=model.A.size+model.B.size+model.bias.size),
        reward_disabled=True, reports=reports)
    (args.output_dir/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (args.output_dir/'replayed_predictions.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(trajectories[0])); writer.writeheader(); writer.writerows(trajectories)
    print(json.dumps(dict(status=report['status'],segments=len(reports),max_difference_N=max(r['max_difference_N'] for r in reports)),ensure_ascii=False))
    return 0 if report['status']=='PASSED' else 1
