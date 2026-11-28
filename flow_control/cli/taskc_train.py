"""单线程CPU、冻结旧B54、有限单口脉冲动作的DQN试训。"""
import argparse
import json
import os
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args(argv)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from flow_control.taskc.rl_trial import run,write_json
    config=json.loads(args.config.read_text())
    if (not 1<=config['episode_slots']<=4 or not 1<=config['episodes_per_seed']<=200
            or not 0<config['seconds_per_seed']<=120 or len(config['seeds'])>3 or not config['seeds']):
        raise ValueError('超出首轮CPU试训预算')
    for key in ('mean_weight','rms_weight','gas_weight_per_kg','switch_weight_per_component','learning_rate'):
        import math
        if not math.isfinite(config[key]) or config[key]<0: raise ValueError('权重/学习率无效')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    write_json(args.output_dir/'config.json',config)
    try:
        result=run(config,args.output_dir)
    except KeyboardInterrupt:
        write_json(args.output_dir/'state.json',dict(status='USER_INTERRUPTED',automatic_resume=False));return 130
    except Exception as exc:
        write_json(args.output_dir/'state.json',dict(status='FAILED',error=str(exc)));raise
    print(json.dumps(dict(status=result['status'],comparisons=result['comparisons']),ensure_ascii=False))
    return 0
