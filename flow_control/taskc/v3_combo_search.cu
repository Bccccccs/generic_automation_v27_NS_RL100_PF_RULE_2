// Each block computes one complete nonlinear deterministic trajectory.
extern "C" __global__ void evaluate_combo(
    int count, const long long* sequences, const float* inputs, const float* basis,
    const int* term_index, const float* term_coefficient,
    const float* hweight, const float* hbias, const float* transition,
    const double* bsum, const float* step, const float* cbias,
    const double* csum, const double* reference, double* metrics) {
    int row = blockIdx.x, tid = threadIdx.x;
    if (row >= count) return;
    __shared__ float state[16], hidden[32], proposal[16], corrected[96];
    if (tid < 16) state[tid] = 0;
    __syncthreads();
    double mean = 0, centered_square = 0;
    for (int t = 0; t < 5000; ++t) {
        int a = t < 2000 ? (int)sequences[row * 4 + t / 500] : 0;
        if (tid < 32) {
            float v = hbias[tid];
            for (int k = 0; k < 16; ++k) v += hweight[tid * 22 + k] * state[k];
            for (int k = 0; k < 6; ++k) v += hweight[tid * 22 + 16 + k] * inputs[a * 6 + k];
            hidden[tid] = tanhf(v) - tanhf(hbias[tid]);
        }
        __syncthreads();
        if (tid < 16) {
            float v = 0;
            for (int k = 0; k < 32; ++k) v += transition[tid * 32 + k] * hidden[k];
            proposal[tid] = tanhf(v);
        }
        __syncthreads();
        if (tid < 16) state[tid] += step[tid] * (proposal[tid] - state[tid]);
        if (tid < 96) {
            float v = cbias[tid];
            for (int slot = 0; slot < 4; ++slot) {
                int action = (int)sequences[row * 4 + slot];
                for (int term = 0; term < 2; ++term) {
                    float coefficient = term_coefficient[action * 2 + term];
                    if (coefficient != 0) {
                        int primitive = term_index[action * 2 + term];
                        v += coefficient * basis[(((slot * 13 + primitive) * 5000 + t) * 96) + tid];
                    }
                }
            }
            corrected[tid] = tanhf(v) - tanhf(cbias[tid]);
        }
        __syncthreads();
        if (tid == 0) {
            double force = reference[t];
            for (int j = 0; j < 16; ++j) force += bsum[j] * state[j];
            for (int j = 0; j < 96; ++j) force += csum[j] * corrected[j];
            double difference = force - mean;
            mean += difference / (t + 1);
            centered_square += difference * (force - mean);
        }
        __syncthreads();
    }
    if (tid == 0) {
        metrics[row * 2] = mean;
        metrics[row * 2 + 1] = sqrt(centered_square / 5000);
    }
}
