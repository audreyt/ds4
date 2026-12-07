#ifndef DS4_DFLASH2_CUDA_CUH
#define DS4_DFLASH2_CUDA_CUH

namespace qwen4_cuda {

static __device__ __forceinline__ uint16_t dfl_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float dfl_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

static __device__ __forceinline__ float dfl_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float dfl_silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void k_qwen4_hist_advance(
        float *hist, const float *rows, uint32_t n_commit, uint32_t C, uint32_t H) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || H == 0u || H > 16u || n_commit == 0u) return;
    float out_v[16];
    if (n_commit >= H) {
        const uint32_t base = n_commit - H;
        for (uint32_t t = 0u; t < H; t++) out_v[t] = rows[(uint64_t)(base + t) * C + c];
    } else {
        const uint32_t keep = H - n_commit;
        for (uint32_t t = 0u; t < keep; t++) out_v[t] = hist[(uint64_t)(t + n_commit) * C + c];
        for (uint32_t t = keep; t < H; t++) out_v[t] = rows[(uint64_t)(t - keep) * C + c];
    }
    for (uint32_t t = 0u; t < H; t++) hist[(uint64_t)t * C + c] = out_v[t];
}

__global__ void k_dfl_capture_tap(
        uint16_t *tap_bf16, const float *src_f32, uint32_t slot,
        uint32_t src_row_off, uint32_t dst_row_off, uint32_t n_rows, uint32_t hidden) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= n_rows || c >= hidden) return;
    const float v = src_f32[(uint64_t)(src_row_off + r) * hidden + c];
    tap_bf16[((uint64_t)(dst_row_off + r) * 5u + slot) * hidden + c] = dfl_f32_to_bf16(v);
}

__global__ void k_dfl_capture_tap4(
        uint16_t *tap_bf16, const float *src_hc_f32, uint32_t slot,
        uint32_t src_row_off, uint32_t dst_row_off, uint32_t n_rows, uint32_t hidden, uint32_t hc) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= n_rows || c >= hidden || hc == 0u) return;
    const float *base = src_hc_f32 + (uint64_t)(src_row_off + r) * (hc * hidden) + c;
    float mean = 0.0f;
    if (hc == 4u) {
        mean = 0.25f * ((base[0] + base[hidden]) + (base[2u * hidden] + base[3u * hidden]));
    } else {
        for (uint32_t s = 0u; s < hc; s++) mean += base[(uint64_t)s * hidden];
        mean /= (float)hc;
    }
    tap_bf16[((uint64_t)(dst_row_off + r) * 5u + slot) * hidden + c] = dfl_f32_to_bf16(mean);
}

template <uint32_t ROWS>
__global__ void k_dfl_linear_bf16_rows(
        float *y_f32, const uint16_t *w_bf16, const char *x_raw,
        uint32_t M, uint32_t N, uint32_t K, uint32_t x_is_bf16) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= N || M == 0u || M > ROWS) return;
    const uint16_t *wr = w_bf16 + (uint64_t)row * K;
    float acc[ROWS];
    #pragma unroll
    for (uint32_t m = 0u; m < ROWS; m++) acc[m] = 0.0f;
    if (x_is_bf16) {
        const uint16_t *xb = (const uint16_t *)x_raw;
        if ((K & 7u) == 0u && !((uintptr_t)wr & 15u) && !((uintptr_t)xb & 15u)) {
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wb = *(const uint4 *)(wr + k);
                const float w0 = __uint_as_float(wb.x << 16), w1 = __uint_as_float(wb.x & 0xffff0000u);
                const float w2 = __uint_as_float(wb.y << 16), w3 = __uint_as_float(wb.y & 0xffff0000u);
                const float w4 = __uint_as_float(wb.z << 16), w5 = __uint_as_float(wb.z & 0xffff0000u);
                const float w6 = __uint_as_float(wb.w << 16), w7 = __uint_as_float(wb.w & 0xffff0000u);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    const uint4 xv = *(const uint4 *)(xb + (uint64_t)m * K + k);
                    acc[m] = __fmaf_rn(w0, __uint_as_float(xv.x << 16), acc[m]);
                    acc[m] = __fmaf_rn(w1, __uint_as_float(xv.x & 0xffff0000u), acc[m]);
                    acc[m] = __fmaf_rn(w2, __uint_as_float(xv.y << 16), acc[m]);
                    acc[m] = __fmaf_rn(w3, __uint_as_float(xv.y & 0xffff0000u), acc[m]);
                    acc[m] = __fmaf_rn(w4, __uint_as_float(xv.z << 16), acc[m]);
                    acc[m] = __fmaf_rn(w5, __uint_as_float(xv.z & 0xffff0000u), acc[m]);
                    acc[m] = __fmaf_rn(w6, __uint_as_float(xv.w << 16), acc[m]);
                    acc[m] = __fmaf_rn(w7, __uint_as_float(xv.w & 0xffff0000u), acc[m]);
                }
            }
        } else if ((K & 3u) == 0u) {
            for (uint32_t k = lane * 4u; k < K; k += 128u) {
                const float w0 = dfl_bf16_to_f32(wr[k + 0u]);
                const float w1 = dfl_bf16_to_f32(wr[k + 1u]);
                const float w2 = dfl_bf16_to_f32(wr[k + 2u]);
                const float w3 = dfl_bf16_to_f32(wr[k + 3u]);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    const uint16_t *xr = xb + (uint64_t)m * K + k;
                    acc[m] = __fmaf_rn(w0, dfl_bf16_to_f32(xr[0]), acc[m]);
                    acc[m] = __fmaf_rn(w1, dfl_bf16_to_f32(xr[1]), acc[m]);
                    acc[m] = __fmaf_rn(w2, dfl_bf16_to_f32(xr[2]), acc[m]);
                    acc[m] = __fmaf_rn(w3, dfl_bf16_to_f32(xr[3]), acc[m]);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const float wv = dfl_bf16_to_f32(wr[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    acc[m] = __fmaf_rn(wv, dfl_bf16_to_f32(xb[(uint64_t)m * K + k]), acc[m]);
                }
            }
        }
    } else {
        const float *xf = (const float *)x_raw;
        if ((K & 7u) == 0u && !((uintptr_t)wr & 15u) && !((uintptr_t)xf & 15u)) {
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wb = *(const uint4 *)(wr + k);
                const float w0 = __uint_as_float(wb.x << 16), w1 = __uint_as_float(wb.x & 0xffff0000u);
                const float w2 = __uint_as_float(wb.y << 16), w3 = __uint_as_float(wb.y & 0xffff0000u);
                const float w4 = __uint_as_float(wb.z << 16), w5 = __uint_as_float(wb.z & 0xffff0000u);
                const float w6 = __uint_as_float(wb.w << 16), w7 = __uint_as_float(wb.w & 0xffff0000u);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    const float4 x0 = *(const float4 *)(xf + (uint64_t)m * K + k);
                    const float4 x1 = *(const float4 *)(xf + (uint64_t)m * K + k + 4u);
                    acc[m] = __fmaf_rn(w0, x0.x, acc[m]);
                    acc[m] = __fmaf_rn(w1, x0.y, acc[m]);
                    acc[m] = __fmaf_rn(w2, x0.z, acc[m]);
                    acc[m] = __fmaf_rn(w3, x0.w, acc[m]);
                    acc[m] = __fmaf_rn(w4, x1.x, acc[m]);
                    acc[m] = __fmaf_rn(w5, x1.y, acc[m]);
                    acc[m] = __fmaf_rn(w6, x1.z, acc[m]);
                    acc[m] = __fmaf_rn(w7, x1.w, acc[m]);
                }
            }
        } else if ((K & 3u) == 0u && !((uintptr_t)wr & 7u) && !((uintptr_t)xf & 15u)) {
            for (uint32_t k = lane * 4u; k < K; k += 128u) {
                const uint2 bits = *(const uint2 *)(wr + k);
                const float w0 = __uint_as_float(bits.x << 16);
                const float w1 = __uint_as_float(bits.x & 0xffff0000u);
                const float w2 = __uint_as_float(bits.y << 16);
                const float w3 = __uint_as_float(bits.y & 0xffff0000u);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    const float4 xv = *(const float4 *)(xf + (uint64_t)m * K + k);
                    acc[m] = __fmaf_rn(w0, xv.x, acc[m]);
                    acc[m] = __fmaf_rn(w1, xv.y, acc[m]);
                    acc[m] = __fmaf_rn(w2, xv.z, acc[m]);
                    acc[m] = __fmaf_rn(w3, xv.w, acc[m]);
                }
            }
        } else if ((K & 3u) == 0u) {
            for (uint32_t k = lane * 4u; k < K; k += 128u) {
                const float w0 = dfl_bf16_to_f32(wr[k + 0u]);
                const float w1 = dfl_bf16_to_f32(wr[k + 1u]);
                const float w2 = dfl_bf16_to_f32(wr[k + 2u]);
                const float w3 = dfl_bf16_to_f32(wr[k + 3u]);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    const float *xr = xf + (uint64_t)m * K + k;
                    acc[m] = __fmaf_rn(w0, xr[0], acc[m]);
                    acc[m] = __fmaf_rn(w1, xr[1], acc[m]);
                    acc[m] = __fmaf_rn(w2, xr[2], acc[m]);
                    acc[m] = __fmaf_rn(w3, xr[3], acc[m]);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const float wv = dfl_bf16_to_f32(wr[k]);
                #pragma unroll
                for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                    acc[m] = __fmaf_rn(wv, xf[(uint64_t)m * K + k], acc[m]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
        const float s = dfl_warp_sum(acc[m]);
        if (lane == 0u) y_f32[(uint64_t)m * N + row] = s;
    }
}

template <uint32_t ROWS>
__global__ void k_dfl_gate_up_swiglu_bf16_rows(
        float *act_f32, const uint16_t *w_gate_bf16, const uint16_t *w_up_bf16,
        const float *x_f32, uint32_t M, uint32_t I, uint32_t K) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= I || M == 0u || M > ROWS) return;
    const uint16_t *wg = w_gate_bf16 + (uint64_t)row * K;
    const uint16_t *wu = w_up_bf16 + (uint64_t)row * K;
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint32_t m = 0u; m < ROWS; m++) { ag[m] = 0.0f; au[m] = 0.0f; }
    if ((K & 7u) == 0u && !((uintptr_t)wg & 15u) && !((uintptr_t)wu & 15u) && !((uintptr_t)x_f32 & 15u)) {
        for (uint32_t k = lane * 8u; k < K; k += 256u) {
            const uint4 bg = *(const uint4 *)(wg + k), bu = *(const uint4 *)(wu + k);
            const float g0 = __uint_as_float(bg.x << 16), g1 = __uint_as_float(bg.x & 0xffff0000u);
            const float g2 = __uint_as_float(bg.y << 16), g3 = __uint_as_float(bg.y & 0xffff0000u);
            const float g4 = __uint_as_float(bg.z << 16), g5 = __uint_as_float(bg.z & 0xffff0000u);
            const float g6 = __uint_as_float(bg.w << 16), g7 = __uint_as_float(bg.w & 0xffff0000u);
            const float u0 = __uint_as_float(bu.x << 16), u1 = __uint_as_float(bu.x & 0xffff0000u);
            const float u2 = __uint_as_float(bu.y << 16), u3 = __uint_as_float(bu.y & 0xffff0000u);
            const float u4 = __uint_as_float(bu.z << 16), u5 = __uint_as_float(bu.z & 0xffff0000u);
            const float u6 = __uint_as_float(bu.w << 16), u7 = __uint_as_float(bu.w & 0xffff0000u);
            #pragma unroll
            for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                const float4 x0 = *(const float4 *)(x_f32 + (uint64_t)m * K + k);
                const float4 x1 = *(const float4 *)(x_f32 + (uint64_t)m * K + k + 4u);
                ag[m] = __fmaf_rn(g0, x0.x, ag[m]); ag[m] = __fmaf_rn(g1, x0.y, ag[m]);
                ag[m] = __fmaf_rn(g2, x0.z, ag[m]); ag[m] = __fmaf_rn(g3, x0.w, ag[m]);
                ag[m] = __fmaf_rn(g4, x1.x, ag[m]); ag[m] = __fmaf_rn(g5, x1.y, ag[m]);
                ag[m] = __fmaf_rn(g6, x1.z, ag[m]); ag[m] = __fmaf_rn(g7, x1.w, ag[m]);
                au[m] = __fmaf_rn(u0, x0.x, au[m]); au[m] = __fmaf_rn(u1, x0.y, au[m]);
                au[m] = __fmaf_rn(u2, x0.z, au[m]); au[m] = __fmaf_rn(u3, x0.w, au[m]);
                au[m] = __fmaf_rn(u4, x1.x, au[m]); au[m] = __fmaf_rn(u5, x1.y, au[m]);
                au[m] = __fmaf_rn(u6, x1.z, au[m]); au[m] = __fmaf_rn(u7, x1.w, au[m]);
            }
        }
    } else if ((K & 3u) == 0u && !((uintptr_t)wg & 7u) && !((uintptr_t)wu & 7u) && !((uintptr_t)x_f32 & 15u)) {
        for (uint32_t k = lane * 4u; k < K; k += 128u) {
            const uint2 bg = *(const uint2 *)(wg + k), bu = *(const uint2 *)(wu + k);
            const float g0 = __uint_as_float(bg.x << 16), g1 = __uint_as_float(bg.x & 0xffff0000u);
            const float g2 = __uint_as_float(bg.y << 16), g3 = __uint_as_float(bg.y & 0xffff0000u);
            const float u0 = __uint_as_float(bu.x << 16), u1 = __uint_as_float(bu.x & 0xffff0000u);
            const float u2 = __uint_as_float(bu.y << 16), u3 = __uint_as_float(bu.y & 0xffff0000u);
            #pragma unroll
            for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                const float4 xv = *(const float4 *)(x_f32 + (uint64_t)m * K + k);
                ag[m] = __fmaf_rn(g0, xv.x, ag[m]); ag[m] = __fmaf_rn(g1, xv.y, ag[m]);
                ag[m] = __fmaf_rn(g2, xv.z, ag[m]); ag[m] = __fmaf_rn(g3, xv.w, ag[m]);
                au[m] = __fmaf_rn(u0, xv.x, au[m]); au[m] = __fmaf_rn(u1, xv.y, au[m]);
                au[m] = __fmaf_rn(u2, xv.z, au[m]); au[m] = __fmaf_rn(u3, xv.w, au[m]);
            }
        }
    } else if ((K & 3u) == 0u) {
        for (uint32_t k = lane * 4u; k < K; k += 128u) {
            const float g0 = dfl_bf16_to_f32(wg[k + 0u]), g1 = dfl_bf16_to_f32(wg[k + 1u]);
            const float g2 = dfl_bf16_to_f32(wg[k + 2u]), g3 = dfl_bf16_to_f32(wg[k + 3u]);
            const float u0 = dfl_bf16_to_f32(wu[k + 0u]), u1 = dfl_bf16_to_f32(wu[k + 1u]);
            const float u2 = dfl_bf16_to_f32(wu[k + 2u]), u3 = dfl_bf16_to_f32(wu[k + 3u]);
            #pragma unroll
            for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                const float *xr = x_f32 + (uint64_t)m * K + k;
                const float xv0 = xr[0], xv1 = xr[1], xv2 = xr[2], xv3 = xr[3];
                ag[m] = __fmaf_rn(g0, xv0, ag[m]); ag[m] = __fmaf_rn(g1, xv1, ag[m]);
                ag[m] = __fmaf_rn(g2, xv2, ag[m]); ag[m] = __fmaf_rn(g3, xv3, ag[m]);
                au[m] = __fmaf_rn(u0, xv0, au[m]); au[m] = __fmaf_rn(u1, xv1, au[m]);
                au[m] = __fmaf_rn(u2, xv2, au[m]); au[m] = __fmaf_rn(u3, xv3, au[m]);
            }
        }
    } else {
        for (uint32_t k = lane; k < K; k += 32u) {
            const float gv = dfl_bf16_to_f32(wg[k]), uv = dfl_bf16_to_f32(wu[k]);
            #pragma unroll
            for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
                const float xv = x_f32[(uint64_t)m * K + k];
                ag[m] = __fmaf_rn(gv, xv, ag[m]);
                au[m] = __fmaf_rn(uv, xv, au[m]);
            }
        }
    }
    #pragma unroll
    for (uint32_t m = 0u; m < ROWS; m++) if (m < M) {
        const float gs = dfl_warp_sum(ag[m]);
        const float us = dfl_warp_sum(au[m]);
        if (lane == 0u) act_f32[(uint64_t)m * I + row] = dfl_silu(gs) * us;
    }
}

__global__ void k_dfl_rmsnorm_bf16(
        float *y_f32, const float *x_f32, const uint16_t *w_bf16,
        uint32_t M, uint32_t H, float eps) {
    const uint32_t m = blockIdx.x;
    if (m >= M || H == 0u) return;
    __shared__ float red[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nsg = blockDim.x >> 5;
    const float *xr = x_f32 + (uint64_t)m * H;
    float *yr = y_f32 + (uint64_t)m * H;
    float sq = 0.0f;
    for (uint32_t c = tid; c < H; c += blockDim.x) {
        const float v = xr[c];
        sq = __fmaf_rn(v, v, sq);
    }
    sq = dfl_warp_sum(sq);
    if (lane == 0u) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t q = 0u; q < nsg; q++) tot += red[q];
    const float r = rsqrtf(tot / (float)H + eps);
    for (uint32_t c = tid; c < H; c += blockDim.x) yr[c] = xr[c] * r * dfl_bf16_to_f32(w_bf16[c]);
}

__global__ void k_dfl_gconv_in(
        float *x_out, const float *x_in, const float *dyn, const uint16_t *base_bf16,
        uint32_t M, uint32_t H, uint32_t gs) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || c >= H || gs == 0u) return;
    const uint32_t grp = H / gs;
    const uint32_t dyn_dim = 4u * grp;
    const uint32_t g = c / gs;
    const float *dm = dyn + (uint64_t)m * dyn_dim;
    float v = (dfl_bf16_to_f32(base_bf16[c]) + dm[g]) * x_in[(uint64_t)m * H + c];
    if (m > 0u) {
        v += (dfl_bf16_to_f32(base_bf16[H + c]) + dm[grp + g]) * x_in[(uint64_t)(m - 1u) * H + c];
    }
    x_out[(uint64_t)m * H + c] = v;
}

__global__ void k_dfl_gconv_res_norm(
        float *h_inout, float *x_out, const float *y_in, const float *dyn,
        const uint16_t *base_bf16, const uint16_t *next_ln_bf16,
        uint32_t M, uint32_t H, uint32_t gs, float eps, uint32_t is_final) {
    const uint32_t m = blockIdx.x;
    if (m >= M || H == 0u || gs == 0u) return;
    __shared__ float red[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nsg = blockDim.x >> 5;
    const uint32_t grp = H / gs;
    const uint32_t dyn_dim = 4u * grp;
    const float *dm = dyn + (uint64_t)m * dyn_dim + 2u * grp;
    const uint16_t *b1 = base_bf16 + 2u * H;

    float sq = 0.0f;
    for (uint32_t c = tid; c < H; c += blockDim.x) {
        const uint32_t g = c / gs;
        float v = (dfl_bf16_to_f32(b1[c]) + dm[g]) * y_in[(uint64_t)m * H + c];
        if (m > 0u) {
            v += (dfl_bf16_to_f32(b1[H + c]) + dm[grp + g]) * y_in[(uint64_t)(m - 1u) * H + c];
        }
        const float nh = h_inout[(uint64_t)m * H + c] + v;
        h_inout[(uint64_t)m * H + c] = nh;
        sq = __fmaf_rn(nh, nh, sq);
    }
    if (is_final != 0u && m == 0u) return;
    sq = dfl_warp_sum(sq);
    if (lane == 0u) red[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t q = 0u; q < nsg; q++) tot += red[q];
    const float r = rsqrtf(tot / (float)H + eps);
    const uint32_t out_m = is_final ? (m - 1u) : m;
    for (uint32_t c = tid; c < H; c += blockDim.x) {
        x_out[(uint64_t)out_m * H + c] = h_inout[(uint64_t)m * H + c] * r * dfl_bf16_to_f32(next_ln_bf16[c]);
    }
}

static __device__ __forceinline__ float dfl_norm_rope_dim(
        float x, const uint16_t *w, const float *rope_inv,
        uint32_t d, uint32_t HD, int32_t pos, float eps,
        float *sh, float *v_buf) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nsg = blockDim.x >> 5;
    float s = dfl_warp_sum(x * x);
    if (lane == 0u) sh[warp] = s;
    __syncthreads();
    float tot = 0.0f;
    for (uint32_t q = 0u; q < nsg; q++) tot += sh[q];
    const float rr = rsqrtf(tot / (float)HD + eps);
    v_buf[d] = rr * x * dfl_bf16_to_f32(w[d]);
    __syncthreads();
    const uint32_t half_hd = HD >> 1;
    const uint32_t i = d & (half_hd - 1u);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)pos * rope_inv[i], &sn, &cs);
    return (d < half_hd) ? (v_buf[d] * cs - v_buf[d + half_hd] * sn)
                         : (v_buf[d] * cs + v_buf[d - half_hd] * sn);
}

__global__ void k_dfl_qkv_norm_rope(
        float *q_f32, char *k_out, char *v_out, const float *src_f32,
        const uint16_t *qn_bf16, const uint16_t *kn_bf16, const float *rope_inv,
        uint32_t mode, uint32_t mc, uint32_t NH, uint32_t NKV, uint32_t HD,
        uint32_t win, int32_t pos0, float eps) {
    const uint32_t m = blockIdx.x;
    const uint32_t y = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (m >= mc || d >= HD) return;
    __shared__ float sh[8];
    __shared__ float v_buf[256];
    const int32_t pm = pos0 + (int32_t)m;
    if (mode == 0u) {
        const uint32_t qkv_dim = (NH + 2u * NKV) * HD;
        const float *src = src_f32 + (uint64_t)m * qkv_dim;
        float *kf = (float *)k_out;
        float *vf = (float *)v_out;
        if (y >= NH + NKV) {
            const uint32_t hv = y - (NH + NKV);
            vf[((uint64_t)m * NKV + hv) * HD + d] = src[(NH + NKV + hv) * HD + d];
        } else if (y < NH) {
            const float x = src[y * HD + d];
            q_f32[((uint64_t)m * NH + y) * HD + d] = dfl_norm_rope_dim(
                x, qn_bf16, rope_inv, d, HD, pm, eps, sh, v_buf);
        } else {
            const uint32_t hk = y - NH;
            const float x = src[(NH + hk) * HD + d];
            kf[((uint64_t)m * NKV + hk) * HD + d] = dfl_norm_rope_dim(
                x, kn_bf16, rope_inv, d, HD, pm, eps, sh, v_buf);
        }
    } else {
        const uint32_t kv_dim = 2u * NKV * HD;
        const uint32_t hk = y % NKV;
        const uint64_t slot = (uint64_t)((uint32_t)pm & (win - 1u));
        const uint64_t dst_off = ((uint64_t)hk * win + slot) * HD + d;
        const float *src = src_f32 + (uint64_t)m * kv_dim;
        uint16_t *rk = (uint16_t *)k_out;
        uint16_t *rv = (uint16_t *)v_out;
        if (y >= NKV) {
            rv[dst_off] = dfl_f32_to_bf16(src[(NKV + hk) * HD + d]);
        } else {
            const float x = src[hk * HD + d];
            rk[dst_off] = dfl_f32_to_bf16(dfl_norm_rope_dim(
                x, kn_bf16, rope_inv, d, HD, pm, eps, sh, v_buf));
        }
    }
}

enum { DS4_DFL_CUDA_DSPLITS = 32u, DS4_DFL_CUDA_DPART = 132u };

__global__ void k_dfl_attn_part(
        float *part, const float *q_buf, const float *kb_buf, const float *vb_buf,
        const uint16_t *rk_bf16, const uint16_t *rv_bf16,
        int32_t pos0, uint32_t is_causal, uint32_t M, uint32_t NH, uint32_t NKV,
        uint32_t HD, uint32_t WIN) {
    const uint32_t g = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t m0 = blockIdx.z * 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t ratio = NH / NKV;
    if (g >= NKV || m0 >= M || ratio > 8u) return;
    const bool active_sg = (warp < ratio);
    const uint32_t hq = active_sg ? (g * ratio + warp) : (g * ratio);

    const int32_t p = pos0;
    const int32_t k0 = p > (int32_t)(WIN - 1u) ? (p - (int32_t)(WIN - 1u)) : 0;
    const uint32_t nctx = p > k0 ? (uint32_t)(p - k0) : 0u;
    uint32_t chunk = (nctx + DS4_DFL_CUDA_DSPLITS - 1u) / DS4_DFL_CUDA_DSPLITS;
    if (chunk < 32u) chunk = 32u;
    const uint32_t j0 = s * chunk;
    const uint32_t cnt = (s < DS4_DFL_CUDA_DSPLITS && nctx > j0) ? min(chunk, nctx - j0) : 0u;
    if (s < DS4_DFL_CUDA_DSPLITS && cnt == 0u) return;

    const uint32_t npt = HD / 32u;
    const uint32_t d0 = lane * npt;
    const float scale = rsqrtf((float)HD);
    float qv[4][4];
    for (uint32_t r = 0u; r < 4u; r++) {
        const uint32_t m = m0 + r;
        for (uint32_t i = 0u; i < 4u; i++) {
            qv[r][i] = (active_sg && m < M && i < npt) ? q_buf[((uint64_t)m * NH + hq) * HD + d0 + i] * scale : 0.0f;
        }
    }

    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][4] = {{0.0f}};

    __shared__ uint16_t s_k[16][128];
    __shared__ uint16_t s_v[16][128];

    if (s == DS4_DFL_CUDA_DSPLITS) {
        if (active_sg) {
            for (uint32_t j = 0u; j < M; j++) {
                const float *kp = kb_buf + ((uint64_t)j * NKV + g) * HD + d0;
                const float *vp = vb_buf + ((uint64_t)j * NKV + g) * HD + d0;
                float kf[4], vf[4];
                for (uint32_t i = 0u; i < 4u; i++) {
                    kf[i] = i < npt ? kp[i] : 0.0f;
                    vf[i] = i < npt ? vp[i] : 0.0f;
                }
                for (uint32_t r = 0u; r < 4u; r++) {
                    const uint32_t m = m0 + r;
                    if (m >= M || (is_causal && j > m)) continue;
                    float dot = 0.0f;
                    for (uint32_t i = 0u; i < 4u; i++) dot = __fmaf_rn(qv[r][i], kf[i], dot);
                    const float sc = dfl_warp_sum(dot);
                    const float mn = fmaxf(mx[r], sc);
                    const float cf = (mx[r] == -INFINITY) ? 0.0f : expf(mx[r] - mn);
                    const float e = expf(sc - mn);
                    l[r] = __fmaf_rn(l[r], cf, e);
                    for (uint32_t i = 0u; i < 4u; i++) o[r][i] = __fmaf_rn(o[r][i], cf, e * vf[i]);
                    mx[r] = mn;
                }
            }
        }
    } else {
        for (uint32_t t0 = 0u; t0 < cnt; t0 += 16u) {
            const uint32_t tcnt = min(16u, cnt - t0);
            for (uint32_t idx = tid; idx < tcnt * HD; idx += 256u) {
                const uint32_t row = idx / HD;
                const uint32_t d = idx - row * HD;
                const uint32_t slot = (uint32_t)(k0 + (int32_t)(j0 + t0 + row)) & (WIN - 1u);
                const uint64_t off = ((uint64_t)g * WIN + slot) * HD + d;
                s_k[row][d] = rk_bf16[off];
                s_v[row][d] = rv_bf16[off];
            }
            __syncthreads();
            if (active_sg) {
                for (uint32_t j = 0u; j < tcnt; j++) {
                    const int32_t kpos = k0 + (int32_t)(j0 + t0 + j);
                    float kf[4], vf[4];
                    for (uint32_t i = 0u; i < 4u; i++) {
                        kf[i] = i < npt ? dfl_bf16_to_f32(s_k[j][d0 + i]) : 0.0f;
                        vf[i] = i < npt ? dfl_bf16_to_f32(s_v[j][d0 + i]) : 0.0f;
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        const uint32_t m = m0 + r;
                        if (m >= M || kpos < p + (int32_t)m - (int32_t)(WIN - 1u)) continue;
                        float dot = 0.0f;
                        for (uint32_t i = 0u; i < 4u; i++) dot = __fmaf_rn(qv[r][i], kf[i], dot);
                        const float sc = dfl_warp_sum(dot);
                        const float mn = fmaxf(mx[r], sc);
                        const float cf = (mx[r] == -INFINITY) ? 0.0f : expf(mx[r] - mn);
                        const float e = expf(sc - mn);
                        l[r] = __fmaf_rn(l[r], cf, e);
                        for (uint32_t i = 0u; i < 4u; i++) o[r][i] = __fmaf_rn(o[r][i], cf, e * vf[i]);
                        mx[r] = mn;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!active_sg) return;
    for (uint32_t r = 0u; r < 4u; r++) {
        const uint32_t m = m0 + r;
        if (m >= M) continue;
        float *pp = part + (((uint64_t)s * NH + hq) * M + m) * DS4_DFL_CUDA_DPART;
        if (lane == 0u) {
            pp[0] = mx[r];
            pp[1] = l[r];
        }
        if (mx[r] > -INFINITY) {
            for (uint32_t i = 0u; i < npt; i++) pp[4u + d0 + i] = o[r][i];
        }
    }
}

__global__ void k_dfl_attn_comb(
        float *out_f32, const float *part, int32_t pos0, uint32_t M,
        uint32_t NH, uint32_t HD, uint32_t WIN) {
    const uint32_t hq = blockIdx.x, m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (hq >= NH || m >= M) return;
    const int32_t p = pos0;
    const int32_t k0 = p > (int32_t)(WIN - 1u) ? (p - (int32_t)(WIN - 1u)) : 0;
    const uint32_t nctx = p > k0 ? (uint32_t)(p - k0) : 0u;
    uint32_t chunk = (nctx + DS4_DFL_CUDA_DSPLITS - 1u) / DS4_DFL_CUDA_DSPLITS;
    if (chunk < 32u) chunk = 32u;
    const uint32_t n_act = nctx > 0u ? ((nctx + chunk - 1u) / chunk) : 0u;
    const uint32_t hm_off = (hq * M + m) * DS4_DFL_CUDA_DPART;
    const uint32_t s_stride = NH * M * DS4_DFL_CUDA_DPART;

    float mx = part[(uint64_t)DS4_DFL_CUDA_DSPLITS * s_stride + hm_off];
    for (uint32_t s = 0u; s < n_act; s++) mx = fmaxf(mx, part[(uint64_t)s * s_stride + hm_off]);

    for (uint32_t d = tid; d < HD; d += blockDim.x) {
        float L = 0.0f, O = 0.0f;
        for (uint32_t s = 0u; s < n_act; s++) {
            const float *pp = part + (uint64_t)s * s_stride + hm_off;
            const float ms = pp[0];
            if (ms == -INFINITY) continue;
            const float cf = expf(ms - mx);
            L = __fmaf_rn(pp[1], cf, L);
            O = __fmaf_rn(pp[4u + d], cf, O);
        }
        {
            const float *pp = part + (uint64_t)DS4_DFL_CUDA_DSPLITS * s_stride + hm_off;
            const float ms = pp[0];
            if (ms != -INFINITY) {
                const float cf = expf(ms - mx);
                L = __fmaf_rn(pp[1], cf, L);
                O = __fmaf_rn(pp[4u + d], cf, O);
            }
        }
        out_f32[((uint64_t)m * NH + hq) * HD + d] = (L > 0.0f) ? (O / L) : 0.0f;
    }
}

__global__ void k_dfl_logits_top16_part(
        float *part_vals, int *part_ids, const float *logits, const uint32_t *suppress_bits,
        uint32_t suppress_words, uint32_t n_draft, uint32_t V, uint32_t ng,
        float mul, uint32_t tk) {
    const uint32_t g = blockIdx.x, j = blockIdx.y;
    if (g >= ng || j >= n_draft || tk == 0u || tk > 32u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rpc = (V + ng - 1u) / ng;
    const uint32_t v0 = g * rpc;
    const uint32_t v1 = min(V, v0 + rpc);
    const uint32_t cnt = (v1 > v0) ? (v1 - v0) : 0u;
    const float *row = logits + (uint64_t)j * V;

    __shared__ float sh_v[8];
    __shared__ int sh_i[8];
    __shared__ int sh_win;
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    __shared__ uint32_t filled;
    if (tid == 0u) filled = 0u;
    __syncthreads();

    for (uint32_t base = 0u; base < cnt; base += 256u) {
        const uint32_t vid = v0 + base + tid;
        float lv = -INFINITY;
        int li = 0x7fffffff;
        if (base + tid < cnt) {
            const uint32_t word = vid >> 5;
            const bool sup = suppress_bits != NULL && suppress_words > 0u && word < suppress_words &&
                ((suppress_bits[word] >> (vid & 31u)) & 1u) != 0u;
            if (!sup) {
                const float sc = row[vid] * mul;
                if (isfinite(sc)) {
                    lv = sc;
                    li = (int)vid;
                }
            }
        }
        const uint32_t want = min(tk, cnt - base);
        for (uint32_t t = 0u; t < want; t++) {
            float bv = lv;
            int bi = li;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sh_v[warp] = bv; sh_i[warp] = bi; }
            __syncthreads();
            if (tid == 0u) {
                float mv = sh_v[0];
                int mi = sh_i[0];
                for (uint32_t w = 1u; w < 8u; w++) {
                    if (sh_v[w] > mv || (sh_v[w] == mv && sh_i[w] < mi)) { mv = sh_v[w]; mi = sh_i[w]; }
                }
                sh_win = mi;
                if (mv > -INFINITY && mi != 0x7fffffff) {
                    if (filled < tk) {
                        uint32_t pos = filled;
                        while (pos > 0u && (mv > best_v[pos - 1u] || (mv == best_v[pos - 1u] && mi < best_i[pos - 1u]))) pos--;
                        for (uint32_t s = filled; s > pos; s--) { best_v[s] = best_v[s - 1u]; best_i[s] = best_i[s - 1u]; }
                        best_v[pos] = mv; best_i[pos] = mi;
                        filled++;
                    } else if (mv > best_v[tk - 1u] || (mv == best_v[tk - 1u] && mi < best_i[tk - 1u])) {
                        uint32_t pos = tk - 1u;
                        while (pos > 0u && (mv > best_v[pos - 1u] || (mv == best_v[pos - 1u] && mi < best_i[pos - 1u]))) pos--;
                        for (uint32_t s = tk - 1u; s > pos; s--) { best_v[s] = best_v[s - 1u]; best_i[s] = best_i[s - 1u]; }
                        best_v[pos] = mv; best_i[pos] = mi;
                    }
                }
            }
            __syncthreads();
            if (li == sh_win && sh_win != 0x7fffffff) {
                lv = -INFINITY;
                li = 0x7fffffff;
            }
        }
    }

    if (tid == 0u) {
        const uint64_t off = ((uint64_t)j * ng + g) * tk;
        for (uint32_t t = 0u; t < tk; t++) {
            part_vals[off + t] = (t < filled) ? best_v[t] : -INFINITY;
            part_ids[off + t] = (t < filled) ? best_i[t] : 0x7fffffff;
        }
    }
}

__global__ void k_dfl_logits_top16_merge(
        float *top_vals, int *top_ids, const float *part_vals, const int *part_ids,
        uint32_t n_draft, uint32_t ng, uint32_t tk) {
    const uint32_t j = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (j >= n_draft || ng > 1020u || tk == 0u || tk > 32u) return;
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    __shared__ int s_win;

    const float *pv = part_vals + (uint64_t)j * ng * tk;
    const int *pi = part_ids + (uint64_t)j * ng * tk;
    uint32_t p[4] = {0u, 0u, 0u, 0u};
    float cv[4];
    int ci[4];
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t g = tid + k * 256u;
        if (g < ng) {
            cv[k] = pv[(uint64_t)g * tk];
            ci[k] = pi[(uint64_t)g * tk];
        } else {
            cv[k] = -INFINITY;
            ci[k] = 0x7fffffff;
        }
    }

    for (uint32_t t = 0u; t < tk; t++) {
        float bv = cv[0];
        int bi = ci[0];
        for (uint32_t k = 1u; k < 4u; k++) {
            if (cv[k] > bv || (cv[k] == bv && ci[k] < bi)) { bv = cv[k]; bi = ci[k]; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_wv[warp] = bv; s_wi[warp] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float mv = s_wv[0];
            int mi = s_wi[0];
            for (uint32_t w = 1u; w < 8u; w++) {
                if (s_wv[w] > mv || (s_wv[w] == mv && s_wi[w] < mi)) { mv = s_wv[w]; mi = s_wi[w]; }
            }
            top_vals[(uint64_t)j * tk + t] = mv;
            top_ids[(uint64_t)j * tk + t] = mi;
            s_win = mi;
        }
        __syncthreads();
        const int win = s_win;
        for (uint32_t k = 0u; k < 4u; k++) {
            if (ci[k] == win && win != 0x7fffffff) {
                p[k]++;
                const uint32_t g = tid + k * 256u;
                if (g < ng && p[k] < tk) {
                    cv[k] = pv[(uint64_t)g * tk + p[k]];
                    ci[k] = pi[(uint64_t)g * tk + p[k]];
                } else {
                    cv[k] = -INFINITY;
                    ci[k] = 0x7fffffff;
                }
            }
        }
    }
}

__global__ void k_dfl_sel_walk(
        int *out_toks, const float *hp, const float *top_vals, const int *top_ids,
        const uint16_t *pred_cb_bf16, const uint16_t *succ_cb_bf16,
        int32_t prev_tok, uint32_t n_draft, uint32_t V, uint32_t rk, uint32_t tk) {
    if (rk == 0u || rk > 512u || tk == 0u || tk > 32u || n_draft == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_a[512];
    __shared__ float s_sc[32];
    __shared__ int s_cand[32];
    __shared__ int s_pred;
    if (tid == 0u) s_pred = (prev_tok >= 0 && (uint32_t)prev_tok < V) ? prev_tok : -1;
    __syncthreads();

    for (uint32_t j = 0u; j < n_draft; j++) {
        const int pred = s_pred;
        if (tid < rk) {
            if (pred >= 0 && (uint32_t)pred < V) {
                s_a[tid] = dfl_bf16_to_f32(pred_cb_bf16[(uint64_t)pred * rk + tid]) *
                           hp[(uint64_t)j * rk + tid];
            } else {
                s_a[tid] = 0.0f;
            }
        }
        __syncthreads();

        for (uint32_t c = warp; c < tk; c += 16u) {
            const int cand = top_ids[(uint64_t)j * tk + c];
            const float tval = top_vals[(uint64_t)j * tk + c];
            const bool ok = cand >= 0 && (uint32_t)cand < V && isfinite(tval);
            float sm = 0.0f;
            if (ok) {
                const uint16_t *sr = succ_cb_bf16 + (uint64_t)cand * rk;
                for (uint32_t r = lane; r < rk; r += 32u) {
                    sm = __fmaf_rn(s_a[r], dfl_bf16_to_f32(sr[r]), sm);
                }
            }
            sm = dfl_warp_sum(sm);
            if (lane == 0u) {
                s_sc[c] = ok ? (tval + sm) : -INFINITY;
                s_cand[c] = ok ? cand : -1;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            int best = -1;
            float bv = -INFINITY;
            for (uint32_t c = 0u; c < tk; c++) {
                if (s_cand[c] >= 0) {
                    const float v = s_sc[c];
                    if (best < 0 || v > bv) { bv = v; best = (int)c; }
                }
            }
            const int chosen = (best >= 0) ? s_cand[best] : 0;
            s_pred = chosen;
            out_toks[j] = chosen;
        }
        __syncthreads();
    }
}

} // namespace qwen4_cuda

extern "C" int ds4_gpu_qwen4_copy_f32_tensor(
        ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t n_floats) {
    using namespace qwen4_cuda;
    if (n_floats == 0u) return 1;
    if (!dst || !src) return 0;
    const uint64_t bytes = n_floats * sizeof(float);
    if (!tensor(dst, bytes) || !tensor(src, bytes)) return 0;
    return cuda_ok(cudaMemcpyAsync(dst->ptr, src->ptr, (size_t)bytes,
                                   cudaMemcpyDeviceToDevice, cuda_decode_stream()),
                   "qwen4 copy_f32 async");
}

extern "C" int ds4_gpu_qwen4_hist_advance_tensor(
        ds4_gpu_tensor *hist, const ds4_gpu_tensor *rows, uint32_t n_commit, uint32_t C, uint32_t H) {
    using namespace qwen4_cuda;
    if (!hist || !rows || n_commit == 0u || C == 0u || H == 0u || H > 16u ||
        !tensor(hist, (uint64_t)H * C * sizeof(float)) ||
        !tensor(rows, (uint64_t)n_commit * C * sizeof(float))) {
        return 0;
    }
    k_qwen4_hist_advance<<<(C + 255u) / 256u, 256u, 0, cuda_decode_stream()>>>(
        (float *)hist->ptr, (const float *)rows->ptr, n_commit, C, H);
    return launched();
}

extern "C" int ds4_gpu_dflash2_capture_tap_tensor(
        ds4_gpu_tensor *tap_bf16, const ds4_gpu_tensor *src_f32, uint32_t slot,
        uint32_t src_row_off, uint32_t dst_row_off, uint32_t n_rows, uint32_t hidden) {
    using namespace qwen4_cuda;
    if (n_rows == 0u) return 1;
    if (!tap_bf16 || !src_f32 || slot >= 5u || hidden == 0u ||
        !tensor(tap_bf16, (uint64_t)(dst_row_off + n_rows) * 5u * hidden * 2u) ||
        !tensor(src_f32, (uint64_t)(src_row_off + n_rows) * hidden * sizeof(float))) {
        return 0;
    }
    k_dfl_capture_tap<<<dim3((hidden + 255u) / 256u, n_rows, 1u), 256u, 0, cuda_decode_stream()>>>(
        (uint16_t *)tap_bf16->ptr, (const float *)src_f32->ptr, slot, src_row_off, dst_row_off, n_rows, hidden);
    return launched();
}

extern "C" int ds4_gpu_dflash2_capture_tap4_tensor(
        ds4_gpu_tensor *tap_bf16, const ds4_gpu_tensor *src_hc_f32, uint32_t slot,
        uint32_t src_row_off, uint32_t dst_row_off, uint32_t n_rows, uint32_t hidden, uint32_t hc) {
    using namespace qwen4_cuda;
    if (n_rows == 0u) return 1;
    if (!tap_bf16 || !src_hc_f32 || slot >= 5u || hidden == 0u || hc == 0u ||
        !tensor(tap_bf16, (uint64_t)(dst_row_off + n_rows) * 5u * hidden * 2u) ||
        !tensor(src_hc_f32, (uint64_t)(src_row_off + n_rows) * hc * hidden * sizeof(float))) {
        return 0;
    }
    k_dfl_capture_tap4<<<dim3((hidden + 255u) / 256u, n_rows, 1u), 256u, 0, cuda_decode_stream()>>>(
        (uint16_t *)tap_bf16->ptr, (const float *)src_hc_f32->ptr, slot, src_row_off, dst_row_off, n_rows, hidden, hc);
    return launched();
}

extern "C" int ds4_gpu_dflash2_linear_bf16_tensor(
        ds4_gpu_tensor *y_f32, const ds4_gpu_tensor *w_bf16, const ds4_gpu_tensor *x,
        uint32_t x_is_bf16, uint32_t M, uint32_t N, uint32_t K, uint64_t w_byte_off, uint64_t x_byte_off) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!y_f32 || !w_bf16 || !x || M > 8u || N == 0u || K == 0u) return 0;
    const uint64_t w_need = w_byte_off + (uint64_t)N * K * 2u;
    const uint64_t x_need = x_byte_off + (uint64_t)M * K * (x_is_bf16 ? 2u : 4u);
    if (!tensor(y_f32, (uint64_t)M * N * sizeof(float)) ||
        !tensor(w_bf16, w_need) ||
        !tensor(x, x_need)) {
        return 0;
    }
    const uint16_t *wp = (const uint16_t *)((const uint8_t *)w_bf16->ptr + w_byte_off);
    const char *xp = (const char *)((const uint8_t *)x->ptr + x_byte_off);
#define DFL_LIN_ROWS(R_) k_dfl_linear_bf16_rows<R_><<<(N + 3u) / 4u, 128u, 0, cuda_decode_stream()>>>( \
        (float *)y_f32->ptr, wp, xp, M, N, K, x_is_bf16 ? 1u : 0u)
    if (M == 1u) { DFL_LIN_ROWS(1u); }
    else if (M == 2u) { DFL_LIN_ROWS(2u); }
    else if (M <= 4u) { DFL_LIN_ROWS(4u); }
    else { DFL_LIN_ROWS(8u); }
#undef DFL_LIN_ROWS
    return launched();
}

extern "C" int ds4_gpu_dflash2_gate_up_swiglu_bf16_tensor(
        ds4_gpu_tensor *act_f32, const ds4_gpu_tensor *w_gate_bf16, const ds4_gpu_tensor *w_up_bf16,
        const ds4_gpu_tensor *x_f32, uint32_t M, uint32_t I, uint32_t K) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!act_f32 || !w_gate_bf16 || !w_up_bf16 || !x_f32 || M > 8u || I == 0u || K == 0u ||
        !tensor(act_f32, (uint64_t)M * I * sizeof(float)) ||
        !tensor(w_gate_bf16, (uint64_t)I * K * 2u) ||
        !tensor(w_up_bf16, (uint64_t)I * K * 2u) ||
        !tensor(x_f32, (uint64_t)M * K * sizeof(float))) {
        return 0;
    }
#define DFL_GU_ROWS(R_) k_dfl_gate_up_swiglu_bf16_rows<R_><<<(I + 3u) / 4u, 128u, 0, cuda_decode_stream()>>>( \
        (float *)act_f32->ptr, (const uint16_t *)w_gate_bf16->ptr, (const uint16_t *)w_up_bf16->ptr, \
        (const float *)x_f32->ptr, M, I, K)
    if (M == 1u) { DFL_GU_ROWS(1u); }
    else if (M == 2u) { DFL_GU_ROWS(2u); }
    else if (M <= 4u) { DFL_GU_ROWS(4u); }
    else { DFL_GU_ROWS(8u); }
#undef DFL_GU_ROWS
    return launched();
}

extern "C" int ds4_gpu_dflash2_rmsnorm_bf16_tensor(
        ds4_gpu_tensor *y_f32, const ds4_gpu_tensor *x_f32, const ds4_gpu_tensor *w_bf16,
        uint32_t M, uint32_t H, float eps) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!y_f32 || !x_f32 || !w_bf16 || H == 0u ||
        !tensor(y_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(x_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(w_bf16, (uint64_t)H * 2u)) {
        return 0;
    }
    k_dfl_rmsnorm_bf16<<<M, 256u, 0, cuda_decode_stream()>>>(
        (float *)y_f32->ptr, (const float *)x_f32->ptr, (const uint16_t *)w_bf16->ptr, M, H, eps);
    return launched();
}

extern "C" int ds4_gpu_dflash2_gconv_in_tensor(
        ds4_gpu_tensor *x_out_f32, const ds4_gpu_tensor *x_in_f32, const ds4_gpu_tensor *dyn_f32,
        const ds4_gpu_tensor *base_bf16, uint32_t M, uint32_t H, uint32_t group_size) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!x_out_f32 || !x_in_f32 || !dyn_f32 || !base_bf16 || H == 0u || group_size == 0u || (H % group_size) != 0u) {
        return 0;
    }
    const uint32_t dyn_dim = 4u * (H / group_size);
    if (!tensor(x_out_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(x_in_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(dyn_f32, (uint64_t)M * dyn_dim * sizeof(float)) ||
        !tensor(base_bf16, 4ull * H * 2u)) {
        return 0;
    }
    k_dfl_gconv_in<<<dim3((H + 255u) / 256u, M, 1u), 256u, 0, cuda_decode_stream()>>>(
        (float *)x_out_f32->ptr, (const float *)x_in_f32->ptr, (const float *)dyn_f32->ptr,
        (const uint16_t *)base_bf16->ptr, M, H, group_size);
    return launched();
}

extern "C" int ds4_gpu_dflash2_gconv_res_norm_tensor(
        ds4_gpu_tensor *h_inout_f32, ds4_gpu_tensor *x_out_f32, const ds4_gpu_tensor *y_f32,
        const ds4_gpu_tensor *dyn_f32, const ds4_gpu_tensor *base_bf16, const ds4_gpu_tensor *next_ln_bf16,
        uint32_t M, uint32_t H, uint32_t group_size, float eps, uint32_t is_final) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!h_inout_f32 || !x_out_f32 || !y_f32 || !dyn_f32 || !base_bf16 || !next_ln_bf16 ||
        H == 0u || group_size == 0u || (H % group_size) != 0u || (is_final && M < 2u)) {
        return 0;
    }
    const uint32_t dyn_dim = 4u * (H / group_size);
    const uint32_t out_rows = is_final ? (M - 1u) : M;
    if (!tensor(h_inout_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(x_out_f32, (uint64_t)out_rows * H * sizeof(float)) ||
        !tensor(y_f32, (uint64_t)M * H * sizeof(float)) ||
        !tensor(dyn_f32, (uint64_t)M * dyn_dim * sizeof(float)) ||
        !tensor(base_bf16, 4ull * H * 2u) ||
        !tensor(next_ln_bf16, (uint64_t)H * 2u)) {
        return 0;
    }
    k_dfl_gconv_res_norm<<<M, 256u, 0, cuda_decode_stream()>>>(
        (float *)h_inout_f32->ptr, (float *)x_out_f32->ptr, (const float *)y_f32->ptr,
        (const float *)dyn_f32->ptr, (const uint16_t *)base_bf16->ptr, (const uint16_t *)next_ln_bf16->ptr,
        M, H, group_size, eps, is_final ? 1u : 0u);
    return launched();
}

extern "C" int ds4_gpu_dflash2_qkv_norm_rope_tensor(
        ds4_gpu_tensor *q_f32, ds4_gpu_tensor *k_out, ds4_gpu_tensor *v_out, const ds4_gpu_tensor *src_f32,
        const ds4_gpu_tensor *qn_bf16, const ds4_gpu_tensor *kn_bf16, const ds4_gpu_tensor *rope_inv_f32,
        uint32_t mode, uint32_t mc, int32_t pos0, uint32_t n_q_head, uint32_t n_kv_head,
        uint32_t head_dim, uint32_t win, float eps) {
    using namespace qwen4_cuda;
    if (mc == 0u) return 1;
    if (!k_out || !v_out || !src_f32 || !kn_bf16 || !rope_inv_f32 ||
        head_dim < 32u || head_dim > 256u || (head_dim & (head_dim - 1u)) != 0u ||
        (mode == 1u && (win == 0u || (win & (win - 1u)) != 0u))) {
        return 0;
    }
    if (mode == 0u) {
        const uint64_t qkv_dim = (uint64_t)(n_q_head + 2u * n_kv_head) * head_dim;
        if (!q_f32 || !qn_bf16 ||
            !tensor(q_f32, (uint64_t)mc * n_q_head * head_dim * sizeof(float)) ||
            !tensor(k_out, (uint64_t)mc * n_kv_head * head_dim * sizeof(float)) ||
            !tensor(v_out, (uint64_t)mc * n_kv_head * head_dim * sizeof(float)) ||
            !tensor(src_f32, (uint64_t)mc * qkv_dim * sizeof(float)) ||
            !tensor(qn_bf16, (uint64_t)head_dim * 2u)) {
            return 0;
        }
    } else {
        const uint64_t kv_dim = 2ull * n_kv_head * head_dim;
        const uint64_t ring_bytes = (uint64_t)n_kv_head * win * head_dim * 2u;
        if (!tensor(k_out, ring_bytes) ||
            !tensor(v_out, ring_bytes) ||
            !tensor(src_f32, (uint64_t)mc * kv_dim * sizeof(float))) {
            return 0;
        }
    }
    if (!tensor(kn_bf16, (uint64_t)head_dim * 2u) ||
        !tensor(rope_inv_f32, (uint64_t)(head_dim / 2u) * sizeof(float))) {
        return 0;
    }
    const uint32_t y_grid = (mode == 0u) ? (n_q_head + 2u * n_kv_head) : (2u * n_kv_head);
    k_dfl_qkv_norm_rope<<<dim3(mc, y_grid, 1u), head_dim, 0, cuda_decode_stream()>>>(
        q_f32 ? (float *)q_f32->ptr : NULL,
        (char *)k_out->ptr,
        (char *)v_out->ptr,
        (const float *)src_f32->ptr,
        qn_bf16 ? (const uint16_t *)qn_bf16->ptr : NULL,
        (const uint16_t *)kn_bf16->ptr,
        (const float *)rope_inv_f32->ptr,
        mode, mc, n_q_head, n_kv_head, head_dim, win, pos0, eps);
    return launched();
}

extern "C" int ds4_gpu_dflash2_attn_tensor(
        ds4_gpu_tensor *out_f32, ds4_gpu_tensor *part_f32, const ds4_gpu_tensor *q_f32,
        const ds4_gpu_tensor *kb_f32, const ds4_gpu_tensor *vb_f32, const ds4_gpu_tensor *rk_bf16,
        const ds4_gpu_tensor *rv_bf16, int32_t pos0, uint32_t is_causal, uint32_t M,
        uint32_t n_q_head, uint32_t n_kv_head, uint32_t head_dim, uint32_t win) {
    using namespace qwen4_cuda;
    if (M == 0u) return 1;
    if (!out_f32 || !part_f32 || !q_f32 || !kb_f32 || !vb_f32 || !rk_bf16 || !rv_bf16 ||
        M > 8u || n_kv_head == 0u || (n_q_head % n_kv_head) != 0u ||
        (n_q_head / n_kv_head) > 8u || head_dim < 32u || head_dim > 128u || (head_dim % 32u) != 0u ||
        win == 0u || (win & (win - 1u)) != 0u) {
        return 0;
    }
    const uint64_t part_need = (uint64_t)(DS4_DFL_CUDA_DSPLITS + 1u) * n_q_head * M * DS4_DFL_CUDA_DPART * sizeof(float);
    const uint64_t ring_bytes = (uint64_t)n_kv_head * win * head_dim * 2u;
    if (!tensor(part_f32, part_need) ||
        !tensor(q_f32, (uint64_t)M * n_q_head * head_dim * sizeof(float)) ||
        !tensor(kb_f32, (uint64_t)M * n_kv_head * head_dim * sizeof(float)) ||
        !tensor(vb_f32, (uint64_t)M * n_kv_head * head_dim * sizeof(float)) ||
        !tensor(rk_bf16, ring_bytes) ||
        !tensor(rv_bf16, ring_bytes) ||
        !tensor(out_f32, (uint64_t)M * n_q_head * head_dim * sizeof(float))) {
        return 0;
    }
    k_dfl_attn_part<<<dim3(n_kv_head, DS4_DFL_CUDA_DSPLITS + 1u, (M + 3u) / 4u), 256u, 0, cuda_decode_stream()>>>(
        (float *)part_f32->ptr, (const float *)q_f32->ptr, (const float *)kb_f32->ptr, (const float *)vb_f32->ptr,
        (const uint16_t *)rk_bf16->ptr, (const uint16_t *)rv_bf16->ptr,
        pos0, is_causal ? 1u : 0u, M, n_q_head, n_kv_head, head_dim, win);
    if (!launched()) return 0;
    k_dfl_attn_comb<<<dim3(n_q_head, M, 1u), 128u, 0, cuda_decode_stream()>>>(
        (float *)out_f32->ptr, (const float *)part_f32->ptr, pos0, M, n_q_head, head_dim, win);
    return launched();
}

extern "C" int ds4_gpu_dflash2_logits_top16_tensor(
        ds4_gpu_tensor *top_vals_f32, ds4_gpu_tensor *top_ids_i32, ds4_gpu_tensor *part_vals_f32,
        ds4_gpu_tensor *part_ids_i32, const ds4_gpu_tensor *logits_f32, const ds4_gpu_tensor *suppress_bits_u32,
        uint32_t suppress_words, uint32_t n_draft, uint32_t V, float output_multiplier, uint32_t top_k) {
    using namespace qwen4_cuda;
    if (n_draft == 0u || V == 0u || top_k == 0u || top_k > 32u ||
        !top_vals_f32 || !top_ids_i32 || !part_vals_f32 || !part_ids_i32 || !logits_f32) {
        return 0;
    }
    const uint32_t tk = top_k;
    uint32_t n_groups = (V + 255u) / 256u;
    if (n_groups == 0u) n_groups = 1u;
    if (n_groups > 1020u) n_groups = 1020u;
    if (!tensor(part_vals_f32, (uint64_t)n_draft * n_groups * tk * sizeof(float)) ||
        !tensor(part_ids_i32, (uint64_t)n_draft * n_groups * tk * sizeof(int32_t)) ||
        !tensor(logits_f32, (uint64_t)n_draft * V * sizeof(float)) ||
        !tensor(top_vals_f32, (uint64_t)n_draft * tk * sizeof(float)) ||
        !tensor(top_ids_i32, (uint64_t)n_draft * tk * sizeof(int32_t))) {
        return 0;
    }
    if (suppress_bits_u32 && suppress_words > 0u &&
        !tensor(suppress_bits_u32, (uint64_t)suppress_words * sizeof(uint32_t))) {
        return 0;
    }
    const uint32_t *sup_ptr = (suppress_bits_u32 && suppress_words > 0u) ? (const uint32_t *)suppress_bits_u32->ptr : NULL;
    const uint32_t sup_w = sup_ptr ? suppress_words : 0u;
    k_dfl_logits_top16_part<<<dim3(n_groups, n_draft, 1u), 256u, 0, cuda_decode_stream()>>>(
        (float *)part_vals_f32->ptr, (int *)part_ids_i32->ptr, (const float *)logits_f32->ptr,
        sup_ptr, sup_w, n_draft, V, n_groups, output_multiplier, tk);
    if (!launched()) return 0;
    k_dfl_logits_top16_merge<<<n_draft, 256u, 0, cuda_decode_stream()>>>(
        (float *)top_vals_f32->ptr, (int *)top_ids_i32->ptr,
        (const float *)part_vals_f32->ptr, (const int *)part_ids_i32->ptr,
        n_draft, n_groups, tk);
    return launched();
}

extern "C" int ds4_gpu_dflash2_sel_walk_tensor(
        ds4_gpu_tensor *out_toks_i32, const ds4_gpu_tensor *hp_f32, const ds4_gpu_tensor *top_vals_f32,
        const ds4_gpu_tensor *top_ids_i32, const ds4_gpu_tensor *pred_cb_bf16, const ds4_gpu_tensor *succ_cb_bf16,
        int32_t prev_tok, uint32_t n_draft, uint32_t V, uint32_t rank, uint32_t top_k) {
    using namespace qwen4_cuda;
    if (!out_toks_i32 || !hp_f32 || !top_vals_f32 || !top_ids_i32 || !pred_cb_bf16 || !succ_cb_bf16 ||
        n_draft == 0u || V == 0u || rank == 0u || rank > 512u || top_k == 0u || top_k > 32u ||
        !tensor(out_toks_i32, (uint64_t)n_draft * sizeof(int32_t)) ||
        !tensor(hp_f32, (uint64_t)n_draft * rank * sizeof(float)) ||
        !tensor(top_vals_f32, (uint64_t)n_draft * top_k * sizeof(float)) ||
        !tensor(top_ids_i32, (uint64_t)n_draft * top_k * sizeof(int32_t)) ||
        !tensor(pred_cb_bf16, (uint64_t)V * rank * 2u) ||
        !tensor(succ_cb_bf16, (uint64_t)V * rank * 2u)) {
        return 0;
    }
    k_dfl_sel_walk<<<1u, 512u, 0, cuda_decode_stream()>>>(
        (int *)out_toks_i32->ptr, (const float *)hp_f32->ptr, (const float *)top_vals_f32->ptr,
        (const int *)top_ids_i32->ptr, (const uint16_t *)pred_cb_bf16->ptr, (const uint16_t *)succ_cb_bf16->ptr,
        prev_tok, n_draft, V, rank, top_k);
    return launched();
}

#endif /* DS4_DFLASH2_CUDA_CUH */
