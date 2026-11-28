"""物理时间加权指标，样本值代表 (start, end] 区间的常值。"""
import numpy as np

FORCES = tuple(f"Fz_S{s}{side}" for s in (1, 2, 3) for side in ("L", "R"))
JETS = (2, 3, 9, 11, 17, 19)


def finite_array(value, shape=None):
    a = np.asarray(value, dtype=float)
    if not np.isfinite(a).all() or (shape is not None and a.shape != shape):
        raise ValueError("缺失、非有限值或形状错误")
    return a


def statistics(start, end, forces, window):
    """裁剪相同物理窗口；禁止空窗、间隙、重叠及覆盖不足。"""
    start, end = finite_array(start), finite_array(end)
    y = finite_array(forces, (len(start), 6))
    lo, hi = finite_array(window, (2,))
    if (start.ndim != 1 or end.shape != start.shape or not len(start)
            or np.any(end <= start) or hi <= lo
            or not np.allclose(start[1:], end[:-1], rtol=0, atol=1e-10)
            or lo < start[0] - 1e-10 or hi > end[-1] + 1e-10):
        raise ValueError("统计窗口覆盖不足或区间不连续")
    w = np.maximum(0, np.minimum(end, hi) - np.maximum(start, lo))
    def summarize(v):
        mean = np.average(v, axis=0, weights=w)
        rms = np.sqrt(np.average((v - mean)**2, axis=0, weights=w))
        return {"mean": np.asarray(mean).tolist(), "rms": np.asarray(rms).tolist(),
                "peak_abs": np.max(np.abs(v[w > 0]), axis=0).tolist()}
    return {"window_s": [float(lo), float(hi)], "duration_s": float(w.sum()),
            "six_report_sum": summarize(y.sum(axis=1)),
            "regions": dict(zip(FORCES, [summarize(y[:, i]) for i in range(6)])),
            "quadrature": "right_endpoint_piecewise_constant", "physical_lift_verified": False}
