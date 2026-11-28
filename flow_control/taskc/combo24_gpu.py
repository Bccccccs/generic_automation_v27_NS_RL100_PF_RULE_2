"""CuPy inference of a frozen spatial residual head and native-window RMS gains."""
import numpy as np

from flow_control.rom.taskb_deep24 import FORCE_SCALE


def device_id(device):
    return int(str(device).removeprefix("cuda:"))


class ComboHead:
    """Keep one copy of a frozen PyTorch head on one CUDA device."""

    def __init__(self, head, device):
        import cupy as cp

        self.cp = cp
        self.device = cp.cuda.Device(device_id(device))
        self.params = {}
        self.attention_heads = [b.mixer.num_heads if b.attention else 0 for b in head.blocks]
        self.eps = {name: mod.eps for name, mod in head.named_modules() if hasattr(mod, "eps")}
        with self.device:
            for key, tensor in head.state_dict().items():
                array = tensor.detach().cpu().numpy()
                # Store dense kernels in input-by-output order for one GEMM over all tokens.
                if key.endswith("weight") and array.ndim == 2:
                    array = array.T
                self.params[key] = cp.asarray(np.ascontiguousarray(array))
            self.gelu = cp.ElementwiseKernel(
                "float32 x", "float32 out",
                "out = .5f*x*(1.f+erff(x*.7071067811865475244f));", "combo24_exact_gelu")

    def linear(self, x, prefix, *, packed=False):
        w = self.params[prefix + ("_weight" if packed else ".weight")]
        b = self.params[prefix + ("_bias" if packed else ".bias")]
        projected = x.reshape(-1, x.shape[-1]) @ w
        return (projected + b).reshape(*x.shape[:-1], w.shape[1])

    def norm(self, x, prefix):
        centered = x - x.mean(axis=-1, keepdims=True)
        var = (centered * centered).mean(axis=-1, keepdims=True)
        scaled = centered / self.cp.sqrt(var + self.eps[prefix])
        return scaled * self.params[prefix+".weight"] + self.params[prefix+".bias"]

    def attention(self, x, prefix, heads):
        cp = self.cp
        batch, tokens, width = x.shape
        dim = width // heads
        packed = self.linear(x, prefix + ".in_proj", packed=True)
        q, k, v = packed.reshape(batch, tokens, 3, heads, dim).transpose(2, 0, 3, 1, 4)
        logits = (q @ k.swapaxes(-1, -2)) * np.float32(dim**-.5)
        weights = cp.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        mixed = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, tokens, width)
        return self.linear(mixed, prefix + ".out_proj")

    def correction(self, zone, force, gate):
        cp = self.cp
        zone = self.linear(cp.asarray(zone), "zone_embedding")
        force = self.linear(cp.asarray(force), "force_embedding")
        values = cp.concatenate((zone, force[:, None, :]), axis=1) + self.params["position"]
        for i, heads in enumerate(self.attention_heads):
            block = f"blocks.{i}"
            x = self.norm(values, block + ".before_mix")
            if heads:
                update = self.attention(x, block + ".mixer", heads)
            else:
                lifted = self.gelu(self.linear(x, block + ".expand"))
                update = self.linear((lifted + lifted.mean(axis=1, keepdims=True)) * .5, block + ".reduce")
            values += update
            x = self.norm(values, block + ".before_mlp")
            x = self.gelu(self.linear(x, block + ".mlp.0"))
            values += self.linear(x, block + ".mlp.2")
        x = self.norm(values[:, -1], "readout.0")
        return (1.5 * cp.asarray(gate)) * cp.tanh(self.linear(x, "readout.1"))

    def predict_context(self, c):
        """Return absolute-in-branch prediction (base plus gated residual) on native ticks."""
        pred = c.base.copy()
        live = np.flatnonzero(c.gate[:, 0] != 0)
        with self.device:
            for start in range(0, len(live), 2048):
                idx = live[start:start+2048]
                correction = self.correction(c.zone[idx], c.force[idx], c.gate[idx])
                pred[idx] += FORCE_SCALE * self.cp.asnumpy(correction).astype(np.float64)
        return pred


def gains_N(off, delta, device):
    """Paired reduction in population standard deviation, in N, for each background and action."""
    import cupy as cp

    off, delta = np.asarray(off), np.asarray(delta)
    if (off.ndim != 2 or delta.ndim != 2 or off.shape[1] != delta.shape[1] or off.shape[1] == 0
            or not np.isfinite(off).all() or not np.isfinite(delta).all()):
        raise ValueError("全关背景与动作增量须为同一原生时间轴的有限二维数组")
    result = np.empty((len(off), len(delta)), dtype=np.float64)
    with cp.cuda.Device(device_id(device)):
        x = cp.asarray(off, dtype=cp.float64)
        x -= x.mean(axis=1, keepdims=True)
        var = (x*x).mean(axis=1, keepdims=True)
        base_rms = cp.sqrt(var)
        for start in range(0, len(delta), 512):
            d = cp.asarray(delta[start:start+512], dtype=cp.float64)
            d -= d.mean(axis=1, keepdims=True)
            energy = var + (d*d).mean(axis=1)
            combined = energy + (2./off.shape[1]) * (x @ d.T)
            rms = cp.sqrt(cp.maximum(0., combined))
            # For almost complete cancellation, evaluate these pairs directly to
            # retain accuracy that the difference of two large energies would lose.
            near_i, near_j = cp.nonzero((energy > 0.) & (combined <= 1e-10*energy))
            for k in range(0, len(near_i), 128):
                i, j = near_i[k:k+128], near_j[k:k+128]
                y = x[i] + d[j]
                rms[i, j] = y.std(axis=1)
            result[:, start:start+len(d)] = cp.asnumpy(base_rms - rms)
    return result
