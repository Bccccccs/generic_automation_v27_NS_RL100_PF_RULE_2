"""将未启动的周期工况缩至2秒，在新目录保存配置和完整队列修订。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shlex
import subprocess
import sys

import yaml
from flow_control.cli.taskb_collect import context_command, replace
from flow_control.cli.taskb_prepare import ROOT, audit_schedule, dump, timeline


def shortened(item):
    item=deepcopy(item)
    frequency=float(item['frequency_hz'])
    cycles=int(2*frequency)
    start=float(item['start'])
    item.update(cycles=cycles, end=round(start+2.3,10),
        events=[[start+k/frequency,start+(k+.5)/frequency,{11:float(next(iter(item['events'][0][2].values())))}] for k in range(cycles)],
        purpose=f'J11 {frequency:g}Hz、50%占空比，2秒/{cycles}周期；完整周期后保留0.3秒恢复。',
        revision='用户2026-11-10选择方案一：12个周期工况全部缩至2秒，档位及频率不变')
    return item


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args(argv)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    plan=json.loads(a.source_plan.read_text());originals=deepcopy(plan['cases']);changes=[]
    for i,item in enumerate(originals):
        if not item['batch'].startswith('periodic'):
            continue
        original=Path(item['case'])
        # 不允许对已经产生CFD原始数据的周期工况直接换合同。
        if (original/'raw_star/timeseries.csv').exists():
            raise ValueError('周期工况已有原始数据，不允许直接缩短')
        new=shortened(item);case=out/item['id'];case.mkdir()
        config=timeline(new['start'],new['end'],new['events'])
        old_config=yaml.safe_load((original/'taskB_actions.yaml').read_text())
        config['taskB']=old_config['taskB'];config['taskB']['purpose']=new['purpose']
        cfg=case/'taskB_actions.yaml';cfg.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
        with (case/'preparation.log').open('x') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/workflow.py'),'actions','--config',str(cfg),'--output-dir',str(case)],stdout=log,stderr=subprocess.STDOUT,check=True)
            new['audit']=audit_schedule(case/'input/actuation_schedule.csv',new)
            cmd=context_command(original);replace(cmd,'--schedule',case/'input/actuation_schedule.csv')
            # 干跑不重复哈希10GB共享前缀；实际运行保留已确认模板清单。
            dry=cmd.copy();replace(dry,'--manifest-template','')
            subprocess.run([*dry,'--out',str(case/'dry_run'),'--execution-mode','dry-run'],stdout=log,stderr=subprocess.STDOUT,check=True)
        (case/'command_context.env').write_text('REPO='+shlex.quote(str(ROOT))+'\nCASE='+shlex.quote(str(case))+'\nCCM_PYTHON='+shlex.quote(sys.executable)+'\nCOMMON=('+shlex.join(cmd[3:])+')\n')
        (case/'COMMANDS.md').write_text('# 已准备未启动\n\n本工况由修订队列自动启动，不要重复运行。动作入口：\n```bash\n'+shlex.join([sys.executable,str(ROOT/'scripts/workflow.py'),'actions','--config',str(cfg),'--output-dir',str(case)])+'\n```\n')
        (case/'AGENT_HANDOFF.md').write_text('# 交接\n- 用户已授权2秒周期方案。\n- 旧工况保留于'+str(original)+'\n- 激励2秒，恢复0.3秒，绝对时间0.6→2.9秒；已逐行审计并dry-run；未启动CFD。\n')
        dump(case/'taskB_action_audit.json',new['audit'])
        new.update(case=str(case),config=str(cfg),previous_case=str(original))
        plan['cases'][i]=new;changes.append(dict(id=new['id'],old_rows=item['audit']['rows'],new_rows=new['audit']['rows'],cycles=new['cycles'],frequency_hz=new['frequency_hz']))
        print(new['id'],new['audit']['rows'],flush=True)
    if len(changes)!=12 or len(plan['cases'])!=77:
        raise ValueError('修订数量不符')
    plan['revision']=dict(source_plan=str(a.source_plan.resolve()),changes=changes,
        saved_steps=sum(x['old_rows']-x['new_rows'] for x in changes),approval='用户选择第一种方案')
    dump(out/'taskB_queue_plan.json',plan)
    dump(out/'revision_summary.json',plan['revision'])
    return 0
