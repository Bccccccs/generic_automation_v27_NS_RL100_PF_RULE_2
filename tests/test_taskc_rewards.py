"""奖励合同的可手算合成回归；这些数值不代表喷口物理效果。"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from flow_control.taskc.environment import LinearROM, Reference, ROMEnvironment, validate_config


CONFIG = Path(__file__).resolve().parents[1] / 'configs/taskc/software_smoke.json'
OFF = [0.] * 6


def config(**changes):
    c = json.loads(CONFIG.read_text())
    c.update(changes)
    return c


def constant_environment(c, *, start=0., reference=None):
    # 无记忆、无动作响应、零输出，成本不依赖复杂动力学或拟合模型。
    model = LinearROM([np.zeros((6, 6))], [np.zeros((6, 6))], np.zeros(6), .01)
    ref = reference or Reference([0., 2.], np.zeros((2, 6)), max_gap_s=2.)
    env = ROMEnvironment(model, ref, c)
    env.reset(start_s=start, output_history=np.zeros((1, 6)), input_history=np.zeros((1, 6)))
    return env


@pytest.mark.parametrize('discard,window,horizon', [(.04, .4, .4), (.04, .37, .4), (0., .41, .4)])
def test_discard_plus_window_must_fit(discard, window, horizon):
    with pytest.raises(ValueError, match=r'启动剔除段.*startup_discard_s.*奖励窗口.*reward_window_s.*总时长.*horizon_s'):
        validate_config(config(startup_discard_s=discard, reward_window_s=window, horizon_s=horizon))


@pytest.mark.parametrize('start', [0., .13])
def test_exact_fit_ready_on_final_step_despite_float_roundoff(start):
    # .1 + .2 在二进制浮点下略大于 .3，但恰好覆盖的窗口应被接受。
    env = constant_environment(config(startup_discard_s=.1, reward_window_s=.2,
                                     horizon_s=.3, L_target=10.), start=start)
    while True:
        _, reward, done, _, info = env.step(OFF)
        if done:
            assert info['reward_window_ready']
            assert info['main_reward'] == -1.
            assert reward == -1.
            break
        assert not info['reward_window_ready']
        assert info['metrics'] is None


def test_default_smoke_config_still_valid():
    assert validate_config(config()) == config()


@pytest.mark.parametrize('key,value', [('rom_dt_s', .003), ('control_dt_s', .015),
                                      ('reward_window_s', .105), ('horizon_s', .405),
                                      ('control_dt_s', .5), ('startup_discard_s', .4)])
def test_existing_time_validation_retained(key, value):
    with pytest.raises(ValueError):
        validate_config(config(**{key: value}))


def test_warmup_costs_and_hold_charge_once_per_decision():
    env = constant_environment(config(gas_weight=2., switch_weight=3., control_dt_s=.03))
    # 三个ROM步、0.5 kg/s，共0.015 kg；一次分量变化收3。
    _, reward, _, _, info = env.step([.5, 0, 0, 0, 0, 0])
    assert not info['reward_window_ready'] and info['metrics'] is None
    assert info['main_reward'] == 0.
    assert info['gas_cost'] == pytest.approx(.03)
    assert info['switch_cost'] == 3.
    assert info['total_reward'] == reward == pytest.approx(-3.03)
    assert [r['switches'] for r in env.logs] == [1, 0, 0]
    _, reward, _, _, info = env.step([.5, 0, 0, 0, 0, 0])
    assert not info['reward_window_ready']
    assert info['switch_cost'] == 0.
    assert info['gas_cost'] == pytest.approx(.03)
    assert reward == pytest.approx(-.03)


def test_warmup_off_without_switch_has_zero_reward():
    env = constant_environment(config(gas_weight=2., switch_weight=3.))
    _, reward, _, _, info = env.step(OFF)
    assert not info['reward_window_ready'] and info['metrics'] is None
    assert reward == info['main_reward'] == info['gas_cost'] == info['switch_cost'] == info['total_reward'] == 0.


def test_ready_main_reward_and_cost_decomposition():
    # 主窗口(.02,.06]四个等长值1,1,3,3，合力mean=2，去均值RMS=1。
    t = np.arange(7) * .01
    forces = np.zeros((7, 6)); forces[:, 0] = [0, 0, 0, 1, 1, 3, 3]
    ref = Reference(t, forces, max_gap_s=.01)
    env = constant_environment(config(horizon_s=.06, startup_discard_s=.02, reward_window_s=.04,
        mean_weight=2., rms_weight=3., mean_scale_N=2., rms_scale_N=1.,
        gas_weight=2., switch_weight=3.), reference=ref)
    env.step(OFF)
    env.step([.5, 0, 0, 0, 0, 0])
    _, reward, done, _, info = env.step([.25, 0, 0, 0, 0, 0])
    assert done and info['reward_window_ready']
    assert info['metrics']['six_report_sum']['mean'] == pytest.approx(2.)
    assert info['metrics']['six_report_sum']['rms'] == pytest.approx(1.)
    assert info['main_reward'] == pytest.approx(-5.)
    assert info['gas_cost'] == pytest.approx(.01)
    # .5 -> .25 也是分量变化，不能只数开关。
    assert info['switch_cost'] == 3.
    assert reward == info['total_reward'] == pytest.approx(-8.01)


def test_full_episode_costs_match_independent_logs_including_startup_and_tail():
    env = constant_environment(config(horizon_s=.07, control_dt_s=.03, startup_discard_s=.02,
                                     reward_window_s=.04, gas_weight=2., switch_weight=2.), start=.13)
    infos = []
    actions = [[.5, 0, 0, 0, 0, 0], [.25, 0, 0, 0, 0, 0], [0, .5, 0, 0, 0, 0]]
    for action in actions:
        _, _, done, _, info = env.step(action)
        infos.append(info)
    assert done
    assert [i['reward_window_ready'] for i in infos] == [False, True, True]
    # 执行时长为.03,.03,.01秒，尾步质量.005kg，不是.015kg。
    assert [i['gas_cost'] for i in infos] == pytest.approx([.03, .015, .01])
    assert [i['switch_cost'] for i in infos] == [2., 2., 4.]
    assert math.fsum(i['gas_cost'] for i in infos) == pytest.approx(.055)
    assert math.fsum(i['switch_cost'] for i in infos) == 8.
    # 从全episode的逐ROM步实际流量和区间重建质量；从相邻向量重数变化，不借用日志switches。
    mass = math.fsum((r['end'] - r['start']) * math.fsum(r['actual']) for r in env.logs)
    previous, changes = OFF, 0
    for row in env.logs:
        changes += sum(old != new for old, new in zip(previous, row['actual']))
        previous = row['actual']
    assert mass == pytest.approx(.0275) and changes == 4
    assert math.fsum(i['gas_cost'] for i in infos) == pytest.approx(2 * mass)
    assert math.fsum(i['switch_cost'] for i in infos) == 2 * changes
    # 主指标默认窗口剔除启动段；它报告的耗气不能用作全episode计费范围。
    assert env.metrics()['gas_kg'] == pytest.approx(.0175)


@pytest.mark.parametrize('gas_weight,switch_weight,expected', [(0., 3., -3.), (2., 0., -.02), (0., 0., 0.)])
def test_zero_cost_weights(gas_weight, switch_weight, expected):
    env = constant_environment(config(gas_weight=gas_weight, switch_weight=switch_weight))
    _, reward, _, _, info = env.step([.5, 0, 0, 0, 0, 0])
    assert reward == pytest.approx(expected)
    if gas_weight == 0: assert info['gas_cost'] == 0.
    if switch_weight == 0: assert info['switch_cost'] == 0.
    # 窗口就绪后，零权重也只关闭对应成本；无成本时reward等于main_reward。
    while not info['reward_window_ready']:
        _, reward, _, _, info = env.step([.5, 0, 0, 0, 0, 0])
    assert info['main_reward'] == 0.
    assert info['switch_cost'] == 0.
    assert reward == pytest.approx(-.02 if gas_weight else 0.)
