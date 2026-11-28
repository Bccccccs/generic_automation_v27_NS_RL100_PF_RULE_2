"""因果 ARX 代理环境。命令=实际流量是显式理想跟随假设。"""
from copy import deepcopy
import numpy as np
from .metrics import finite_array, statistics


def validate_config(c):
    positive = ("rom_dt_s", "control_dt_s", "horizon_s", "reward_window_s",
                "mean_scale_N", "rms_scale_N", "per_jet_max", "total_max", "max_delta")
    for k in positive:
        if not np.isfinite(c[k]) or c[k] <= 0:
            raise ValueError(f"{k} 必须有限且为正")
    for k in ("control_dt_s", "horizon_s", "reward_window_s"):
        ratio = c[k] / c["rom_dt_s"]
        if not np.isclose(ratio, round(ratio), rtol=0, atol=1e-8):
            raise ValueError(f"{k} 必须是 ROM 步长整数倍")
    if c["horizon_s"] < c["control_dt_s"]:
        raise ValueError("时长配置错误")
    for k in ("mean_weight", "rms_weight", "gas_weight", "switch_weight", "min_dwell_s", "startup_discard_s"):
        if not np.isfinite(c[k]) or c[k] < 0:
            raise ValueError(f"{k} 必须有限非负")
    if c["startup_discard_s"] >= c["horizon_s"]:
        raise ValueError("启动剔除段覆盖整个运行")
    # 与 step 的窗口就绪判断使用相同的秒级容差，允许浮点表示的边界相等。
    if c["startup_discard_s"] + c["reward_window_s"] > c["horizon_s"] + 1e-12:
        raise ValueError("启动剔除段 startup_discard_s + 奖励窗口 reward_window_s "
                         "必须 <= 总时长 horizon_s")
    if c["target_kind"] not in ("software_test", "user_confirmed"):
        raise ValueError("目标必须显式指定来源")
    mode = c.get("mean_mode", "track_target")
    if mode == "track_target":
        if not np.isfinite(c["L_target"]):
            raise ValueError("目标必须有限")
    elif mode == "minimize_upward_mean":
        if c.get("upward_sign") not in (-1, 1) or not np.isfinite(c.get("mean_reference_N", np.nan)):
            raise ValueError("方向性目标必须给出向上符号和有限归一化参考")
    else:
        raise ValueError("未知平均升力目标模式")
    if not isinstance(c["max_active"], int) or not 1 <= c["max_active"] <= 6:
        raise ValueError("max_active 错误")
    combos = c["supported_combinations"]
    if not combos:
        raise ValueError("必须显式登记已支持组合")
    for combo in combos:
        if not combo or len(set(combo)) != len(combo) or any(i not in range(6) for i in combo):
            raise ValueError("喷口组合索引错误")
    if c["actuator_assumption"] != "ideal_tracking":
        raise ValueError("尚未实现其他执行器映射")
    return deepcopy(c)


def objective_cost(mean, rms, c):
    """均值/去均值RMS成本；方向性模式不把负力拉向零。"""
    if c.get("mean_mode", "track_target") == "minimize_upward_mean":
        mean_cost = c["mean_weight"] * c["upward_sign"] * (mean - c["mean_reference_N"]) / c["mean_scale_N"]
    else:
        # 保持既有目标跟踪的权重语义。
        mean_cost = c["mean_weight"] * ((mean - c["L_target"]) / c["mean_scale_N"])**2
    return float(mean_cost + c["rms_weight"] * (rms / c["rms_scale_N"])**2)


class LinearROM:
    """y[k+1] = bias + Σ A[i] y[k-i] + Σ B[i] u[k-i]；单位 N、kg/s。

    B[0] 为刚施加动作。旧 B54 的缩放、延迟必须通过审查后转换，不能直接读取。
    """
    def __init__(self, A, B, bias, dt_s):
        self.A, self.B = finite_array(A).copy(), finite_array(B).copy()
        self.bias = finite_array(bias, (6,)).copy()
        if (self.A.ndim != 3 or self.B.ndim != 3 or self.A.shape[1:] != (6, 6)
                or self.B.shape[1:] != (6, 6) or not len(self.A) or not len(self.B)
                or not np.isfinite(dt_s) or dt_s <= 0):
            raise ValueError("ARX 系数或步长无效")
        self.dt_s = dt_s


class Reference:
    def __init__(self, times, forces, *, max_gap_s):
        if not np.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("必须显式声明允许的参考插值间隔")
        self._times = finite_array(times).copy()
        self._forces = finite_array(forces, (len(self._times), 6)).copy()
        if (self._times.ndim != 1 or len(self._times) < 2 or np.any(np.diff(self._times) <= 0)
                or np.any(np.diff(self._times) > max_gap_s + 1e-12)):
            raise ValueError("参考时间必须严格递增")

    def at(self, t, *, causal=False):
        if not np.isfinite(t) or t < self._times[0] or t > self._times[-1]:
            raise ValueError("参考时间越界，禁止外推/补零/循环")
        if causal:
            index = min(len(self._times)-1, np.searchsorted(self._times, t + 1e-12, side="right") - 1)
            return self._forces[index].copy()
        return np.array([np.interp(t, self._times, self._forces[:, i]) for i in range(6)])


class ROMEnvironment:
    def __init__(self, model, reference, config):
        self.model, self.reference = model, reference
        self.config = validate_config(config)
        if not np.isclose(model.dt_s, self.config["rom_dt_s"], rtol=0, atol=1e-12):
            raise ValueError("ROM 步长不能任意改变")
        self.initialized = False

    def reset(self, *, seed=0, start_s=0., output_history=None, input_history=None):
        self.initialized = False
        c, m = self.config, self.model
        self.reference.at(start_s)
        self.reference.at(start_s + c["horizon_s"])
        # 真实模型调用方必须提供经过审查的历史；零历史仅由软件冒烟显式提供。
        self.y_history = finite_array(output_history, (len(m.A), 6)).copy()
        self.u_history = finite_array(input_history, (len(m.B), 6)).copy()
        self.rng = np.random.default_rng(seed)
        self.start_s, self.index = float(start_s), 0
        self.previous = self.u_history[0].copy()
        for u in self.u_history:
            self._validate_action(u, check_switch=False)
        self.last_switch = -float("inf")
        self.logs = []
        self.initialized = True
        return self._observation(), {"seed": seed, "proxy_with_reference": True,
                "actuator_assumption": "ideal_tracking", "reference_sampling": "causal_previous_hold", "rl_ready": False,
                "cfd_replacement_accepted": False}

    @property
    def time(self):
        return self.start_s + self.index * self.model.dt_s

    def _observation(self):
        # 仅当前参考+预测及过去历史；不把未来参考暴露给策略。
        absolute = self.reference.at(self.time, causal=True) + self.y_history[0]
        return np.concatenate((absolute, self.y_history.ravel(), self.u_history.ravel())).copy()

    def _validate_action(self, action, check_switch=True):
        c = self.config
        a = finite_array(action, (6,))
        active = tuple(np.flatnonzero(a > 0).tolist())
        if (np.any(a < 0) or np.any(a > c["per_jet_max"]) or a.sum() > c["total_max"] + 1e-12
                or len(active) > c["max_active"]
                or (active and list(active) not in [sorted(x) for x in c["supported_combinations"]])):
            raise ValueError("动作超出已登记支持域")
        if check_switch and np.any(a != self.previous):
            if np.max(np.abs(a - self.previous)) > c["max_delta"] + 1e-12:
                raise ValueError("动作变化幅度超限")
            if self.time - self.last_switch < c["min_dwell_s"] - 1e-12:
                raise ValueError("动作切换过快")
        return a.copy()

    def step(self, action):
        if not self.initialized:
            raise RuntimeError("先 reset")
        c, m = self.config, self.model
        total = round(c["horizon_s"] / m.dt_s)
        if self.index >= total:
            raise RuntimeError("episode 已结束")
        a = self._validate_action(action)
        switched = int(np.count_nonzero(a != self.previous))
        if switched:
            self.last_switch = self.time
        count = min(round(c["control_dt_s"] / m.dt_s), total - self.index)
        for j in range(count):
            begin = self.time
            uh = np.concatenate((a[None], self.u_history[:-1]))
            y = m.bias + np.einsum("lij,lj->i", m.A, self.y_history) + np.einsum("lij,lj->i", m.B, uh)
            if not np.isfinite(y).all():
                raise ValueError("ROM 发散")
            self.index += 1
            absolute = finite_array(self.reference.at(self.time, causal=True) + y, (6,))
            self.y_history = np.concatenate((y[None], self.y_history[:-1]))
            self.u_history = uh
            self.logs.append({"start": begin, "end": self.time, "forces": absolute.tolist(),
                              "command": a.tolist(), "actual": a.tolist(), "delta": y.tolist(),
                              "switches": switched if j == 0 else 0})
        self.previous = a.copy()
        lo = max(self.start_s + c["startup_discard_s"], self.time - c["reward_window_s"])
        ready = self.time - lo >= c["reward_window_s"] - 1e-12
        main_reward, metrics = 0., None
        if ready:
            metrics = self.metrics((lo, self.time))
            main = metrics["six_report_sum"]
            main_reward = -objective_cost(main["mean"], main["rms"], c)
        # 成本覆盖整个 episode，仅收取本次决策的执行时长/分量变化；不随统计窗重复收费。
        gas_cost = float(c["gas_weight"] * a.sum() * count * m.dt_s)
        switch_cost = float(c["switch_weight"] * switched)
        reward = float(main_reward - gas_cost - switch_cost)
        return self._observation(), float(reward), self.index == total, False, {
            "reward_window_ready": ready, "metrics": metrics, "time_s": self.time,
            "main_reward": float(main_reward), "gas_cost": gas_cost,
            "switch_cost": switch_cost, "total_reward": reward}

    def metrics(self, window=None):
        if not self.logs:
            raise ValueError("无数据")
        window = window or (self.start_s + self.config["startup_discard_s"], self.time)
        result = statistics([r["start"] for r in self.logs], [r["end"] for r in self.logs],
                            [r["forces"] for r in self.logs], window)
        lo, hi = window
        weights = np.array([max(0, min(r["end"], hi) - max(r["start"], lo)) for r in self.logs])
        result["gas_kg"] = float(np.dot(weights, [sum(r["actual"]) for r in self.logs]))
        result["switches"] = sum(r["switches"] for r in self.logs if lo <= r["start"] < hi)
        result["peak_total_flow_kg_s"] = max(sum(r["actual"]) for r, w in zip(self.logs, weights) if w > 0)
        return result


class Baseline:
    def __init__(self, kind, action, period_s=0.1, duty=0.5):
        if kind not in ("off", "fixed", "periodic") or period_s <= 0 or not 0 < duty < 1:
            raise ValueError("基线参数无效")
        self.kind, self.action, self.period, self.duty = kind, finite_array(action, (6,)), period_s, duty

    def __call__(self, elapsed_s, observation):
        on = self.kind == "fixed" or (self.kind == "periodic" and elapsed_s % self.period < self.period * self.duty)
        return self.action.copy() if on else np.zeros(6)
