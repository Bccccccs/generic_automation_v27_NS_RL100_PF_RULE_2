"""CPU 合成线性系统软件冒烟；不训练策略、不读取 Task B 求解数据。"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from flow_control.taskc.environment import Baseline, LinearROM, Reference, ROMEnvironment, validate_config


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    c = validate_config(json.loads(args.config.read_text()))
    if c["target_kind"] != "software_test":
        p.error("此命令仅接受 software_test 目标")
    # 测试矩阵/参考完全合成，无物理参数或效果含义。
    m = LinearROM([np.eye(6)*0.8], [np.eye(6)*0.2], np.zeros(6), c["rom_dt_s"])
    t = np.linspace(0, c["horizon_s"], round(c["horizon_s"]/c["rom_dt_s"])+1)
    ref = Reference(t, np.sin(2*np.pi*5*t)[:, None]*np.ones((1, 6)), max_gap_s=c["rom_dt_s"])
    results, logs, reward_totals = {}, {}, {}
    for kind in ("off", "fixed", "periodic"):
        env = ROMEnvironment(m, ref, c)
        obs, _ = env.reset(seed=17, output_history=np.zeros((1, 6)), input_history=np.zeros((1, 6)))
        policy = Baseline(kind, [0.5, 0, 0, 0, 0, 0], period_s=0.08)
        done = False
        totals = dict.fromkeys(("main_reward", "gas_cost", "switch_cost", "total_reward"), 0.)
        while not done:
            obs, reward, done, _, info = env.step(policy(env.time, obs))
            env.logs[-1]["reward"] = reward
            env.logs[-1]["reward_window_ready"] = info["reward_window_ready"]
            for key in totals:
                env.logs[-1][key] = info[key]
                totals[key] += info[key]
        results[kind] = env.metrics()
        logs[kind] = env.logs
        reward_totals[kind] = totals
    args.output_dir.mkdir(parents=True, exist_ok=False)
    payload = {"evidence": "software_test_synthetic_only", "physical_effect_evidence": False,
               "proxy_with_reference": True, "reference_sampling": "causal_previous_hold", "rl_ready": False, "cfd_replacement_accepted": False,
               "seed": 17, "config": c, "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
               "results": results, "episode_reward_totals": reward_totals,
               "model": {"A": m.A.tolist(), "B": m.B.tolist(), "bias": m.bias.tolist()},
               "reference_times": t.tolist(), "reference_forces": [ref.at(x).tolist() for x in t]}
    for filename, value in (("results.json", payload), ("rollouts.json", logs)):
        (args.output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(args.output_dir.resolve())
    return 0
