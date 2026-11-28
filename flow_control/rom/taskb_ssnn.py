"""CPU 模型、训练侧流量标定和自由滚动。"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from flow_control.rom.taskb_ssnn_data import Case

SEEDS = (17, 29, 43)
STATE_SIZES = (8, 16)
HIDDEN = 32
WINDOW = 96
EPOCHS = 120
SMOKE_EPOCHS = 80
LEARNING_RATE = 0.008
INPUT_LAGS = 200
OUTPUT_LAGS = 10
ARX_RIDGE = 0.002
ARX_MAX_POLE_AT_1MS = 0.9999
PULSE_RIDGE = 0.001
FLOW_RETENTION = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98)


def balanced_rms(series: list[np.ndarray], floor: float) -> np.ndarray:
    return np.sqrt(np.maximum(np.mean([np.mean(x**2, axis=0) for x in series], axis=0), floor**2))


def signed_magnitudes(x: np.ndarray) -> np.ndarray:
    return np.stack((np.maximum(x, 0), np.maximum(-x, 0)), axis=-1)


def low_pass(values: np.ndarray, retention: np.ndarray) -> np.ndarray:
    result = np.empty_like(values)
    previous = np.zeros_like(values[0])
    for i, row in enumerate(values):
        previous = retention * previous + (1 - retention) * row
        result[i] = previous
    return result


def predict_flow(commands: np.ndarray, retention: np.ndarray, gain: np.ndarray) -> np.ndarray:
    fitted = low_pass(signed_magnitudes(commands), retention) * gain
    return fitted[:, :, 0] - fitted[:, :, 1]


def fit_flow(cases: list[Case], dt_ratio: float) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """标定每口的增益与因果衰减，训练工况等权，正负各有一个增益。"""
    retention = np.zeros((6, 2))
    gains = np.ones((6, 2))
    audit = []
    cases = [case for case in cases if case.mask.any()]
    weights = [case.mask / np.sqrt(case.mask.sum()) for case in cases]
    targets = np.vstack([case.actual * w[:, None] for case, w in zip(cases, weights, strict=True)])
    commands = [signed_magnitudes(case.commands) for case in cases]
    for jet in range(6):
        signed = [u[:, jet] * [1, -1] for u in commands]
        target = targets[:, jet]
        identity = np.vstack([u * w[:, None] for u, w in zip(signed, weights, strict=True)]).sum(axis=1)
        identity_loss = best_loss = np.sum((identity - target)**2)
        for memory in (base**dt_ratio for base in FLOW_RETENTION):
            design = np.vstack([low_pass(u, np.asarray(memory)) * w[:, None] for u, w in zip(signed, weights, strict=True)])
            # 两个增益的非负最小二乘，枚举两个坐标轴和内部解。
            both = np.linalg.lstsq(design, target, rcond=None)[0]
            for gain in (both, np.array([1.0, 0.0]),
                         np.array([0.0, 1.0]), np.zeros(2)):
                if np.any(gain < 0):
                    continue
                # 单轴时重新求最优增益。
                axis = np.flatnonzero(gain)
                if len(axis) == 1:
                    column = design[:, axis[0]]
                    gain[axis[0]] = max(0.0, (column @ target) / (column @ column)) if np.any(column) else 0.0
                loss = np.sum((design @ gain - target)**2)
                if loss + 1e-12 < best_loss:
                    best_loss = loss
                    retention[jet] = memory
                    gains[jet] = np.where(np.any(design != 0, axis=0), gain, 1.0)
        audit.append({"identity_rmse_kg_s": float(np.sqrt(identity_loss / len(cases))),
                      "mapped_rmse_kg_s": float(np.sqrt(best_loss / len(cases)))})
    return retention, gains, audit


class StateSpaceNN(nn.Module):
    def __init__(self, size: int, dt_ratio: float):
        super().__init__()
        self.size = size
        self.dt_ratio = dt_ratio
        self.hidden = nn.Linear(size + 6, HIDDEN)
        self.transition = nn.Linear(HIDDEN, size, bias=False)
        self.readout = nn.Linear(size, 6, bias=False)
        self.step_logits = nn.Parameter(torch.linspace(-3.5, 0.3, size))

    def rollout(self, commands: torch.Tensor, initial: torch.Tensor | None = None):
        state = commands.new_zeros((len(commands), self.size)) if initial is None else initial
        step = 0.015 + 0.485 * self.step_logits.sigmoid()
        step = -(torch.log1p(-step) * self.dt_ratio).expm1()
        equilibrium = self.hidden.bias.tanh()
        states = []
        for action in commands.unbind(dim=1):
            change = self.hidden(torch.cat((state, action), dim=1)).tanh() - equilibrium
            proposal = self.transition(change).tanh()
            state = state + step * (proposal - state)
            states.append(state)
        states = torch.stack(states, dim=1)
        return self.readout(states), states


def case_score(predictions: list[np.ndarray], data: list[np.ndarray]) -> float:
    return float(np.mean([np.sqrt(np.mean((p - y)**2, axis=0)).mean()
                          for p, y in zip(predictions, data, strict=True)]))


def padded(series: list[np.ndarray]) -> torch.Tensor:
    array = np.zeros((len(series), max(map(len, series)), 6), dtype=np.float32)
    for row, x in zip(array, series, strict=True):
        row[:len(x)] = x
    return torch.from_numpy(array)


def fit_ssnn(
    train_u: list[np.ndarray], train_y: list[np.ndarray],
    dev_u: list[np.ndarray], dev_y: list[np.ndarray], *,
    train_masks: list[np.ndarray], dev_masks: list[np.ndarray], size: int, seed: int, epochs: int, dt_ratio: float,
) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    model = StateSpaceNN(size, dt_ratio).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    whole_train = padded(train_u)
    whole_dev = padded(dev_u)
    window = round(WINDOW / dt_ratio)
    segments = [(case, start, min(start + window, len(u)))
                for case, u in enumerate(train_u) for start in range(0, len(u), window)]
    inputs = padded([train_u[case][start:end] for case, start, end in segments])
    targets = padded([train_y[case][start:end] for case, start, end in segments])
    weights = torch.zeros(inputs.shape[:2])
    for row, (case, start, end) in enumerate(segments):
        weights[row, :end - start] = torch.from_numpy(train_masks[case][start:end])
        weights[row] /= len(train_u) * int(train_masks[case].sum())
    batches = [slice(i, i + 64) for i in range(0, len(segments), 64)] if dt_ratio < 1 else [slice(None)]
    scored_targets = [y[mask] for y, mask in zip(dev_y, dev_masks, strict=True)]
    case_indices = torch.tensor([case for case, _, _ in segments])
    # 首窗取拼接的零状态，其余窗取该工况前一预测步的状态。
    start_indices = torch.tensor([start for _, start, _ in segments])
    best_score = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        with torch.no_grad():
            _, states = model.rollout(whole_train)
            initial = torch.cat((states.new_zeros((len(train_u), 1, size)), states), dim=1)
            initial = initial[case_indices, start_indices]
        optimizer.zero_grad()
        epoch_loss = 0.0
        for batch in batches:
            predicted, _ = model.rollout(inputs[batch], initial[batch])
            loss = ((predicted - targets[batch]).square().mean(dim=-1) * weights[batch]).sum()
            loss.backward()
            epoch_loss += float(loss.detach())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.inference_mode():
            predicted, _ = model.rollout(whole_dev)
            score = case_score([p[:len(mask)][mask] for p, mask in zip(predicted.numpy(), dev_masks, strict=True)],
                               scored_targets)
        history.append({"epoch": epoch, "train_loss": epoch_loss, "dev_normalized_rmse": score})
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best = copy.deepcopy(model.state_dict())
    if not np.isfinite(best_score):
        raise ValueError("SS-NN 开发集整段滚动得分非有限")
    return best, {"state_size": size, "seed": seed, "best_epoch": best_epoch,
                  "dev_normalized_rmse": best_score, "history": history}


def delays(stride: int) -> np.ndarray:
    """原生网格保留 5 ms 内的逐步输入，随后每 1 ms 取一个滞后。"""
    return np.unique(np.r_[np.arange(INPUT_LAGS) * stride, np.arange(5 * stride)])


def lags(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    past = np.pad(x, ((int(taps[-1]), 0), (0, 0)))
    index = int(taps[-1]) + np.arange(len(x))[:, None] - taps
    return past[index].reshape(len(x), -1)


def ridge(rows, width: int, penalty: float) -> np.ndarray:
    gram = np.eye(width) * penalty
    response = np.zeros((width, 6))
    for features, target in rows:
        gram += (features.T @ features) / len(features)
        response += (features.T @ target) / len(features)
    return np.linalg.solve(gram, response)


def fit_arx(u: list[np.ndarray], y: list[np.ndarray], masks: list[np.ndarray], stride: int) -> tuple[np.ndarray, dict]:
    input_delays = delays(stride)
    output_delays = np.arange(1, OUTPUT_LAGS + 1)
    rows = ((np.column_stack((lags(x, input_delays), lags(target, output_delays)))[mask], target[mask])
            for x, target, mask in zip(u, y, masks, strict=True))
    coefficients = ridge(rows, 6 * (len(input_delays) + OUTPUT_LAGS), ARX_RIDGE)
    lag_weights = coefficients[-6 * OUTPUT_LAGS:].reshape(OUTPUT_LAGS, 6, 6)
    companion = np.zeros((6 * OUTPUT_LAGS, 6 * OUTPUT_LAGS))
    companion[:6] = lag_weights.reshape(-1, 6).T
    companion[6:, :-6] = np.eye(6 * (OUTPUT_LAGS - 1))
    radius = float(np.abs(np.linalg.eigvals(companion)).max())
    limit = ARX_MAX_POLE_AT_1MS**(1 / stride)
    factor = min(1.0, limit / radius) if radius else 1.0
    # A_l 乘以 factor**l 将所有特征根沿半径同比缩放。
    lag_weights *= factor**output_delays[:, None, None]
    return coefficients, {"raw_spectral_radius": radius, "pole_scale": factor,
                          "final_spectral_radius": radius * factor}


def pulse_design(x: np.ndarray, stride: int) -> np.ndarray:
    return lags(signed_magnitudes(x).reshape(len(x), -1), delays(stride))


def fit_pulses(cases: list[Case], u: list[np.ndarray], y: list[np.ndarray], stride: int) -> np.ndarray:
    taps = delays(stride)
    coefficients = np.zeros((len(taps), 6, 2, 6))
    for jet in range(6):
        for sign_index, sign in enumerate((1, -1)):
            examples = [(x, target, case.mask) for case, x, target in zip(cases, u, y, strict=True)
                        if case.kind == "single" and np.any(case.commands[:, jet] * sign > 0)
                        and not np.any(case.commands[:, jet] * sign < 0)]
            if not examples:
                raise ValueError(f"训练集缺少第 {jet + 1} 路、符号 {sign} 的单口脉冲")
            rows = ((lags(np.maximum(sign * x[:, jet:jet + 1], 0), taps)[mask], target[mask])
                    for x, target, mask in examples)
            coefficients[:, jet, sign_index] = ridge(rows, len(taps), PULSE_RIDGE)
    return coefficients.reshape(-1, 6)


def predict_normalized(kind: str, model, x: np.ndarray, stride: int) -> np.ndarray:
    if kind == "ssnn":
        with torch.inference_mode():
            output, _ = model.rollout(torch.as_tensor(x[None], dtype=torch.float32))
        return output.numpy()[0].astype(float)
    if kind == "pulse":
        return pulse_design(x, stride) @ model
    if kind != "arx":
        raise ValueError(f"未知模型 {kind}")
    taps = delays(stride)
    predicted = np.zeros((len(x) + OUTPUT_LAGS, 6))
    n_features = len(taps) * 6
    forced = lags(x, taps) @ model[:n_features]
    for i, force in enumerate(forced):
        prediction = force + predicted[i:i + OUTPUT_LAGS][::-1].ravel() @ model[n_features:]
        if not np.isfinite(prediction).all():
            raise ValueError(f"ARX 自由滚动在第 {i + 1} 步出现非有限值")
        predicted[i + OUTPUT_LAGS] = prediction
    return predicted[OUTPUT_LAGS:]
