"""Replay a fitted pair ROM and its conservative full-window recommendation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_spatial24 as common
from flow_control.rom import taskb_pair_direction as pair
from flow_control.rom.taskb_spatial_refine import LocalMemoryROM
from flow_control.rom.taskb_ssnn_data import FORCES, sha256


def load(path):
    lock=json.loads((path/'lock.json').read_text())
    for name,digest in lock['files'].items():
        if sha256(path/name)!=digest:
            raise ValueError(f'模型文件指纹不符 {name}')
    anchor=LocalMemoryROM.load(path/'anchor.pt')
    heads={}
    for name in lock['heads']:
        head=pair.InteractionNet(lock['node_size'])
        head.load_state_dict(torch.load(path/(name+'.pt'),map_location='cpu',weights_only=True))
        heads[name]=head.eval()
    with np.load(path/'gp.npz',allow_pickle=False) as f:
        gp=pair.ResidualGP(f['x'],f['alpha'])
    return anchor,heads,gp,lock


@torch.inference_mode()
def waveforms(encoded,heads):
    result={'additive':encoded.additive}
    for name,head in heads.items():
        if encoded.edge is None:
            result[name]=encoded.additive
        else:
            correction=head(torch.from_numpy(encoded.edge),torch.from_numpy(encoded.gate))
            result[name]=encoded.additive+1000*correction.double().numpy()
    return result


def scores(encoded,waves,gp,margin,off):
    if off.shape!=encoded.additive.shape or not np.isfinite(off).all():
        raise ValueError('全关参考的六区和时钟必须与动作一致')
    scores={k:float(pair.rms_change(v,off)) for k,v in waves.items()}
    scores['gp']=scores['additive']+(float(gp.predict(pair.descriptor(encoded,off))[0]) if encoded.descriptor is not None else 0.)
    recommend=encoded.descriptor is not None and max(scores[k] for k in ('additive','direction29','direction17'))<0 and scores['gp']+margin<0
    return scores,bool(recommend)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','schedule','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--head',choices=['additive','wave29','direction29','direction17','history29','zero29'],default='direction29')
    parser.add_argument('--reference',type=Path,help='对应同初态全关 CSV，用于整窗方向评分')
    parser.add_argument('--history-model',type=Path,help='可选的启喷前历史修正权重目录')
    args=parser.parse_args(argv)
    history_head=args.head in ('history29','zero29')
    if history_head and (args.history_model is None or args.reference is None):
        parser.error('历史分支需要 --history-model 和同初态 --reference')
    if args.history_model is not None and not history_head:
        parser.error('--history-model 需要 --head history29 或 zero29')
    torch.set_num_threads(1)
    t,u=common.schedule(args.schedule)
    anchor,heads,gp,lock=load(args.model)
    e=pair.encode(anchor,u)
    waves=waveforms(e,heads)
    if args.reference:
        from flow_control.rom.taskb_ssnn_data import read_csv
        ref=read_csv(args.reference,('physical_time',*FORCES))
        idx=np.searchsorted(np.rint(ref[:,0]*10000).astype(int),np.rint(t*10000).astype(int))
        if np.any(idx>=len(ref)) or not np.allclose(ref[idx,0],t,atol=1e-8,rtol=0):
            raise ValueError('全关参考物理时钟不匹配')
        values,recommend=scores(e,waves,gp,lock['margin_N'],ref[idx,1:])
        if history_head:
            from flow_control.rom.taskb_pair_history import condition
            folder=args.history_model
            history_lock=json.loads((folder/'lock.json').read_text())
            file=folder/(args.head+'.pt')
            if (history_lock['base_lock']!=sha256(args.model/'lock.json')
                    or history_lock['files'][file.name]!=sha256(file)):
                raise ValueError('历史分支与基础模型指纹不匹配')
            head=pair.InteractionNet(history_lock['node_size'])
            head.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            feature=condition(e,u,ref[idx,1:],use_history=args.head=='history29')
            waves[args.head]=waveforms(feature,{args.head:head.eval()})[args.head]
            values[args.head]=float(pair.rms_change(waves[args.head],ref[idx,1:]))
            recommend=recommend and values[args.head]<0
        print(json.dumps(dict(predicted_change_N=values,recommend_reduction=recommend),ensure_ascii=False))
    with args.out.open('x') as f:
        np.savetxt(f,np.column_stack((t,waves[args.head])),delimiter=',',comments='',
                   header=','.join(['physical_time',*['delta_'+z for z in FORCES]]))
    return 0
