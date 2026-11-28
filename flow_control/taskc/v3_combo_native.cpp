// Frozen v3 deterministic backbone with precomputed linear memory features.
#include <cmath>
#include <cstdint>

extern "C" void point_rollout(
    int n, const int64_t* actions, const float* inputs, const float* basis,
    const int32_t* term_index, const float* term_coefficient,
    const float* hweight, const float* hbias, const float* transition,
    const float* breadout, const float* step, const float* cbias,
    const float* readout, const double* scale, float* output) {
    float state[16] = {}, hidden[32], proposal[16], correction[96];
    for (int t = 0; t < n; ++t) {
        int a = t < 2000 ? actions[t / 500] : 0;
        for (int j = 0; j < 32; ++j) {
            float v = hbias[j];
            for (int k = 0; k < 16; ++k) v += hweight[j * 22 + k] * state[k];
            for (int k = 0; k < 6; ++k) v += hweight[j * 22 + 16 + k] * inputs[a * 6 + k];
            hidden[j] = std::tanh(v) - std::tanh(hbias[j]);
        }
        for (int j = 0; j < 16; ++j) {
            float v = 0;
            for (int k = 0; k < 32; ++k) v += transition[j * 32 + k] * hidden[k];
            proposal[j] = std::tanh(v);
        }
        for (int j = 0; j < 16; ++j) state[j] += step[j] * (proposal[j] - state[j]);
        for (int j = 0; j < 96; ++j) {
            float v = cbias[j];
            for (int slot = 0; slot < 4; ++slot) {
                int action = actions[slot];
                for (int term = 0; term < 2; ++term) {
                    float coefficient = term_coefficient[action * 2 + term];
                    if (coefficient != 0) {
                        int primitive = term_index[action * 2 + term];
                        v += coefficient * basis[(((slot * 13 + primitive) * 5000 + t) * 96) + j];
                    }
                }
            }
            correction[j] = std::tanh(v) - std::tanh(cbias[j]);
        }
        for (int region = 0; region < 6; ++region) {
            float v = 0, c = 0;
            for (int j = 0; j < 16; ++j) v += breadout[region * 16 + j] * state[j];
            for (int j = 0; j < 96; ++j) c += readout[region * 96 + j] * correction[j];
            output[t * 6 + region] = static_cast<float>((v + c) * scale[region]);
        }
    }
}


// One-path causal colored residual, using the same pre-indexed innovation streams.
extern "C" void noise_rollout(
    int n, const float* innovation, const float* local, const float* cosine,
    const float* sine, const float* loading, const float* local_noise,
    const float* shared_noise, float* output) {
    float real[3] = {}, imag[3] = {};
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < 3; ++j) {
            float r = real[j] * cosine[j] - imag[j] * sine[j];
            float i = real[j] * sine[j] + imag[j] * cosine[j];
            real[j] = r + innovation[t * 3 + j] * shared_noise[t * 6 + j * 2];
            imag[j] = i + innovation[t * 3 + j] * shared_noise[t * 6 + j * 2 + 1];
        }
        for (int region = 0; region < 6; ++region) {
            float value = 0;
            for (int j = 0; j < 3; ++j) value += real[j] * loading[j * 6 + region];
            output[t * 6 + region] = local_noise[t * 6 + region] * local[t * 6 + region] + value;
        }
    }
}
