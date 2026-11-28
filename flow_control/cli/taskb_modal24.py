"""Fit or replay direct fixed-pole multiple-input six-output ROMs."""
import argparse
from pathlib import Path

import numpy as np

from flow_control.cli import taskb_spatial24 as common
from flow_control.cli.taskb_deep24 import split
from flow_control.rom import taskb_modal24 as modal, taskb_spatial24 as spatial
from flow_control.rom.taskb_spatial_geometry import read_geometry
from flow_control.rom.taskb_spatial_refine import valid_ticks
from flow_control.rom.taskb_ssnn_data import FORCES, sha256


def train(args):
    cases, _, _ = common.load_training(args.data)
    training, held, _ = split(cases, args.hold)
    geometry, measured = read_geometry(args.inspection, args.mapping)
    zones = np.asarray(measured['region_index'])
    stats = []
    for case in training:
        features = modal.encode(spatial.pack_commands(case.commands), geometry, zones)
        stats.append(modal.sufficient_statistics(case, features, valid_ticks(case)))
    args.out.mkdir(parents=True, exist_ok=False)
    for method, size in [('linear', modal.LINEAR_DIM), ('quadratic', stats[0][1].shape[0])]:
        weights = modal.fit(stats, size)
        np.savez_compressed(args.out/(method+'.npz'), weights=weights, geometry=geometry, zones=zones)
    common.save(args.out/'lock.json', dict(fit=[c.case_id for c in training], holdout=[c.case_id for c in held],
        ridge=modal.RIDGE, data=sha256(args.data/'dataset_manifest.csv'), geometry=sha256(args.inspection),
        source=sha256(Path(modal.__file__)), weights={m:sha256(args.out/(m+'.npz')) for m in ['linear','quadratic']},
        **common.FLAGS))


def predict(model, commands):
    with np.load(model, allow_pickle=False) as f:
        weights=f['weights']
        features=modal.encode(commands, f['geometry'], f['zones'], interactions=len(weights)>modal.LINEAR_DIM)
        return modal.decode(features, weights)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    fit = sub.add_parser('train')
    for key in ['data','inspection','out']:
        fit.add_argument('--'+key, type=Path, required=True)
    fit.add_argument('--mapping', type=Path, default=common.ROOT/'configs/mappings/B02_report_mapping.csv')
    fit.add_argument('--hold', type=int, nargs='*', default=[])
    forecast = sub.add_parser('predict')
    for key in ['model','schedule','out']:
        forecast.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.stage == 'train':
        train(args)
    else:
        t,u = common.schedule(args.schedule)
        values = predict(args.model, u)
        with args.out.open('x') as stream:
            np.savetxt(stream, np.column_stack((t,values)), delimiter=',',comments='',
                       header=','.join(['physical_time', *['delta_'+z for z in FORCES]]))
    return 0
