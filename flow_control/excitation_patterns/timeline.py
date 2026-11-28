"""显式绝对时间动作；窗口边沿、各口流量和求解步长均来自配置。"""

from __future__ import annotations

import math

from .common import ActuationConfig, ScheduleTable


def generate(config: ActuationConfig):
    if config.n_jets != 24 or not math.isfinite(config.start_time) or config.start_time < 0:
        raise ValueError("explicit_timeline requires 24 jets and a finite non-negative start_time")
    if not config.intervals:
        raise ValueError("explicit_timeline requires intervals")
    switches, flows, durations, steps = [], [], [], []
    start = config.start_time
    for interval in config.intervals:
        end, dt = float(interval["end"]), float(interval["time_step"])
        if not all(math.isfinite(x) for x in (end, dt)) or end <= start or dt <= 0:
            raise ValueError("interval end and time_step must be finite, positive and increasing")
        count = (end - start) / dt
        if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-7):
            raise ValueError("interval duration must be an integer multiple of its time_step")
        row = [0.0] * 24
        for name, value in interval.get("massflows", {}).items():
            if name not in {f"J{i:02d}" for i in range(1, 25)}:
                raise ValueError(f"invalid nozzle {name!r}; use J01..J24")
            value = float(value)
            if not math.isfinite(value) or (value < 0 and not config.allow_suction):
                raise ValueError("mass flow must be finite and non-negative unless allow_suction is true")
            row[int(name[1:]) - 1] = value
        switches.append([int(value != 0) for value in row])
        flows.append(row)
        durations.append(round(end - start, 12))
        steps.append(dt)
        start = end
    table = ScheduleTable(switches, flows, durations, steps)
    return table, {"absolute_time": True, "end_time_seconds": start}, []
