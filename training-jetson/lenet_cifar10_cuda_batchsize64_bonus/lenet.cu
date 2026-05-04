#include "lenet.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <time.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static LeNet5 *d_lenet = NULL;
static LeNet5 *d_deltas = NULL;

static float *d_batch_input = NULL;
static float *d_batch_l1 = NULL;
static float *d_batch_l2 = NULL;
static float *d_batch_l3 = NULL;
static float *d_batch_l4 = NULL;
static float *d_batch_l5 = NULL;
static float *d_batch_output = NULL;

static float *d_err_input = NULL;
static float *d_err_l1 = NULL;
static float *d_err_l2 = NULL;
static float *d_err_l3 = NULL;
static float *d_err_l4 = NULL;
static float *d_err_l5 = NULL;
static float *d_err_output = NULL;

static int current_max_batch_size = 0;

static uint8 *d_labels = NULL;
static int d_labels_capacity = 0;

static float *h_pinned_batch = NULL;
static size_t h_pinned_batch_cap = 0;

static float *h_pinned_logits = NULL;
static size_t h_pinned_logits_cap = 0;

static float f32rand(void)
{
    return ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
}

static void EnsurePinnedHostBatch(size_t need_bytes)
{
    if (h_pinned_batch && need_bytes <= h_pinned_batch_cap)
        return;
    if (h_pinned_batch)
    {
        CUDA_CHECK(cudaFreeHost(h_pinned_batch));
        h_pinned_batch = NULL;
        h_pinned_batch_cap = 0;
    }
    CUDA_CHECK(cudaHostAlloc((void **)&h_pinned_batch, need_bytes, cudaHostAllocDefault));
    h_pinned_batch_cap = need_bytes;
}

static void EnsurePinnedHostLogits(size_t need_bytes)
{
    if (h_pinned_logits && need_bytes <= h_pinned_logits_cap)
        return;
    if (h_pinned_logits)
    {
        CUDA_CHECK(cudaFreeHost(h_pinned_logits));
        h_pinned_logits = NULL;
        h_pinned_logits_cap = 0;
    }
    CUDA_CHECK(cudaHostAlloc((void **)&h_pinned_logits, need_bytes, cudaHostAllocDefault));
    h_pinned_logits_cap = need_bytes;
}

static void EnsureDeviceLabels(int batchSize)
{
    if (batchSize <= d_labels_capacity)
        return;
    if (d_labels)
        CUDA_CHECK(cudaFree(d_labels));
    CUDA_CHECK(cudaMalloc((void **)&d_labels, (size_t)batchSize * sizeof(uint8)));
    d_labels_capacity = batchSize;
}

static void EnsureBatchedMemory(int batchSize)
{
    if (batchSize <= current_max_batch_size)
        return;

    if (d_batch_input)
    {
        CUDA_CHECK(cudaFree(d_batch_input));
        CUDA_CHECK(cudaFree(d_batch_l1));
        CUDA_CHECK(cudaFree(d_batch_l2));
        CUDA_CHECK(cudaFree(d_batch_l3));
        CUDA_CHECK(cudaFree(d_batch_l4));
        CUDA_CHECK(cudaFree(d_batch_l5));
        CUDA_CHECK(cudaFree(d_batch_output));
        CUDA_CHECK(cudaFree(d_err_input));
        CUDA_CHECK(cudaFree(d_err_l1));
        CUDA_CHECK(cudaFree(d_err_l2));
        CUDA_CHECK(cudaFree(d_err_l3));
        CUDA_CHECK(cudaFree(d_err_l4));
        CUDA_CHECK(cudaFree(d_err_l5));
        CUDA_CHECK(cudaFree(d_err_output));
        d_batch_input = NULL;
    }

    CUDA_CHECK(cudaMalloc((void **)&d_batch_input,
                          (size_t)batchSize * INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_l1,
                          (size_t)batchSize * LAYER1 * LENGTH_FEATURE1 * LENGTH_FEATURE1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_l2,
                          (size_t)batchSize * LAYER2 * LENGTH_FEATURE2 * LENGTH_FEATURE2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_l3,
                          (size_t)batchSize * LAYER3 * LENGTH_FEATURE3 * LENGTH_FEATURE3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_l4,
                          (size_t)batchSize * LAYER4 * LENGTH_FEATURE4 * LENGTH_FEATURE4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_l5,
                          (size_t)batchSize * LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_batch_output, (size_t)batchSize * OUTPUT * sizeof(float)));

    CUDA_CHECK(cudaMalloc((void **)&d_err_input,
                          (size_t)batchSize * INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_l1,
                          (size_t)batchSize * LAYER1 * LENGTH_FEATURE1 * LENGTH_FEATURE1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_l2,
                          (size_t)batchSize * LAYER2 * LENGTH_FEATURE2 * LENGTH_FEATURE2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_l3,
                          (size_t)batchSize * LAYER3 * LENGTH_FEATURE3 * LENGTH_FEATURE3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_l4,
                          (size_t)batchSize * LAYER4 * LENGTH_FEATURE4 * LENGTH_FEATURE4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_l5,
                          (size_t)batchSize * LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_err_output, (size_t)batchSize * OUTPUT * sizeof(float)));

    current_max_batch_size = batchSize;
}


__global__ void conv_forward_batched_kernel(
    const float *input,
    float *output,
    const float *weight,
    const float *bias,
    int N,
    int in_ch,
    int out_ch,
    int in_side,
    int out_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    int oc = z % out_ch;
    int n = z / out_ch;

    if (n < N && x < out_side && y < out_side && oc < out_ch)
    {
        float sum = 0.0f;
        for (int ic = 0; ic < in_ch; ++ic)
        {
            for (int ky = 0; ky < LENGTH_KERNEL; ++ky)
            {
                for (int kx = 0; kx < LENGTH_KERNEL; ++kx)
                {
                    int in_idx = n * (in_ch * in_side * in_side)
                               + ic * (in_side * in_side)
                               + (y + ky) * in_side + (x + kx);
                    int w_idx = ((ic * out_ch + oc) * LENGTH_KERNEL + ky) * LENGTH_KERNEL + kx;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
        int o_base = n * (out_ch * out_side * out_side) + oc * (out_side * out_side) + y * out_side + x;
        output[o_base] = fmaxf(0.0f, sum + bias[oc]);
    }
}

__global__ void maxpool_forward_batched_kernel(
    const float *input,
    float *output,
    int N,
    int channels,
    int in_side,
    int out_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    int c = z % channels;
    int n = z / channels;

    if (n < N && x < out_side && y < out_side && c < channels)
    {
        int in_x = x * 2;
        int in_y = y * 2;
        int in_plane = c * (in_side * in_side);
        int n_off = n * (channels * in_side * in_side);
        float m = input[n_off + in_plane + in_y * in_side + in_x];

        for (int dy = 0; dy < 2; ++dy)
        {
            for (int dx = 0; dx < 2; ++dx)
            {
                float v = input[n_off + in_plane + (in_y + dy) * in_side + (in_x + dx)];
                if (v > m)
                    m = v;
            }
        }
        int o_plane = c * (out_side * out_side);
        int n_out = n * (channels * out_side * out_side);
        output[n_out + o_plane + y * out_side + x] = m;
    }
}

/* One thread per (batch, output logit); OUTPUT is small so this is fine. */
__global__ void fc_forward_batched_kernel(
    const float *input,
    float *output,
    const float *weight,
    const float *bias,
    int N,
    int in_len,
    int out_len)
{
    int n = blockIdx.x;
    int o = threadIdx.x;
    if (n >= N || o >= out_len)
        return;

    float sum = bias[o];
    const float *in_row = input + (size_t)n * in_len;
    for (int i = 0; i < in_len; ++i)
        sum += in_row[i] * weight[i * out_len + o];
    output[(size_t)n * out_len + o] = sum;
}

__global__ void output_error_batched_kernel(
    const float *output,
    float *err,
    const uint8 *labels,
    int N)
{
    int o = threadIdx.x;
    int n = blockIdx.x;
    if (n < N && o < OUTPUT)
    {
        float target = (o == (int)labels[n]) ? 1.0f : 0.0f;
        err[(size_t)n * OUTPUT + o] = output[(size_t)n * OUTPUT + o] - target;
    }
}

__global__ void accumulate_fc_bias_kernel(const float *errors_next, float *deltas_b, int N, int out_len)
{
    int j = threadIdx.x;
    if (j >= out_len)
        return;
    float s = 0.0f;
    for (int n = 0; n < N; ++n)
        s += errors_next[(size_t)n * out_len + j];
    deltas_b[j] += s;
}

__global__ void fc_backward_batched_kernel(
    const float *errors_next,
    float *errors_curr,
    const float *features_curr,
    const float *weights,
    float *deltas_w,
    int N,
    int in_len,
    int out_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (n >= N || i >= in_len)
        return;

    float feat = features_curr[(size_t)n * in_len + i];
    float err_to_input = 0.0f;
    for (int j = 0; j < out_len; ++j)
    {
        float en = errors_next[(size_t)n * out_len + j];
        err_to_input += en * weights[i * out_len + j];
        atomicAdd(&deltas_w[i * out_len + j], feat * en);
    }
    errors_curr[(size_t)n * in_len + i] = err_to_input * (feat > 0.0f ? 1.0f : 0.0f);
}

__global__ void maxpool_backward_batched_kernel(
    const float *input_features,
    const float *output_errors,
    float *input_errors,
    int N,
    int channels,
    int in_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    int c = z % channels;
    int n = z / channels;
    int out_side = in_side / 2;

    if (n < N && x < out_side && y < out_side && c < channels)
    {
        int n_in = n * (channels * in_side * in_side);
        int n_out = n * (channels * out_side * out_side);
        int c_in = c * (in_side * in_side);
        int c_out = c * (out_side * out_side);

        int max_x = 0, max_y = 0;
        float max_v = -1e10f;

        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                float v = input_features[n_in + c_in + (y * 2 + i) * in_side + (x * 2 + j)];
                if (v > max_v)
                {
                    max_v = v;
                    max_y = y * 2 + i;
                    max_x = x * 2 + j;
                }
            }
        }

        float oe = output_errors[n_out + c_out + y * out_side + x];
        int win_idx = n_in + c_in + max_y * in_side + max_x;
        atomicAdd(&input_errors[win_idx], oe);
    }
}

__global__ void conv_backward_batched_kernel(
    const float *in_features,
    float *in_errors,
    const float *out_errors,
    const float *weights,
    float *deltas_w,
    float *deltas_b,
    int N,
    int in_ch,
    int out_ch,
    int in_side,
    int out_side)
{
    int kx = threadIdx.x;
    int ky = threadIdx.y;
    int ic = blockIdx.x;
    int oc = blockIdx.y;

    if (ic >= in_ch || oc >= out_ch || kx >= LENGTH_KERNEL || ky >= LENGTH_KERNEL)
        return;

    size_t w_base = ((size_t)ic * out_ch + oc) * LENGTH_KERNEL * LENGTH_KERNEL;
    float dw_all = 0.0f;

    for (int n = 0; n < N; ++n)
    {
        size_t in_n = (size_t)n * in_ch * in_side * in_side;
        size_t out_n = (size_t)n * out_ch * out_side * out_side;
        float dw = 0.0f;

        for (int y = 0; y < out_side; ++y)
        {
            for (int x = 0; x < out_side; ++x)
            {
                float oe = out_errors[out_n + (size_t)oc * out_side * out_side + y * out_side + x];
                dw += in_features[in_n + (size_t)ic * in_side * in_side + (y + ky) * in_side + (x + kx)] * oe;

                float wv = weights[w_base + (size_t)ky * LENGTH_KERNEL + kx];
                int in_y = y + ky;
                int in_x = x + kx;
                size_t ie_idx = in_n + (size_t)ic * in_side * in_side + in_y * in_side + in_x;
                atomicAdd(&in_errors[ie_idx], oe * wv);
            }
        }
        dw_all += dw;
    }

    atomicAdd(&deltas_w[w_base + (size_t)ky * LENGTH_KERNEL + kx], dw_all);

    if (ic == 0 && kx == 0 && ky == 0)
    {
        float db = 0.0f;
        for (int n = 0; n < N; ++n)
        {
            size_t out_n = (size_t)n * out_ch * out_side * out_side;
            for (int y = 0; y < out_side; ++y)
            {
                for (int x = 0; x < out_side; ++x)
                {
                    db += out_errors[out_n + (size_t)oc * out_side * out_side + y * out_side + x];
                }
            }
        }
        atomicAdd(&deltas_b[oc], db);
    }
}

__global__ void relu_grad_batched_kernel(float *errors, const float *features, int total_elems)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_elems)
        errors[i] *= (features[i] > 0.0f ? 1.0f : 0.0f);
}

__global__ void update_params_kernel(float *param, const float *grad, int n, float lr, float grad_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        param[i] -= lr * grad[i] * grad_scale;
}

static void LaunchForwardBatched(int N)
{
    dim3 block(16, 16);

    dim3 grid1((LENGTH_FEATURE1 + block.x - 1) / block.x,
               (LENGTH_FEATURE1 + block.y - 1) / block.y,
               N * LAYER1);
    conv_forward_batched_kernel<<<grid1, block>>>(
        d_batch_input, d_batch_l1,
        (float *)d_lenet->weight0_1, (float *)d_lenet->bias0_1,
        N, INPUT, LAYER1, LENGTH_FEATURE0, LENGTH_FEATURE1);

    dim3 grid2((LENGTH_FEATURE2 + block.x - 1) / block.x,
               (LENGTH_FEATURE2 + block.y - 1) / block.y,
               N * LAYER2);
    maxpool_forward_batched_kernel<<<grid2, block>>>(
        d_batch_l1, d_batch_l2, N, LAYER2, LENGTH_FEATURE1, LENGTH_FEATURE2);

    dim3 grid3((LENGTH_FEATURE3 + block.x - 1) / block.x,
               (LENGTH_FEATURE3 + block.y - 1) / block.y,
               N * LAYER3);
    conv_forward_batched_kernel<<<grid3, block>>>(
        d_batch_l2, d_batch_l3,
        (float *)d_lenet->weight2_3, (float *)d_lenet->bias2_3,
        N, LAYER2, LAYER3, LENGTH_FEATURE2, LENGTH_FEATURE3);

    dim3 grid4((LENGTH_FEATURE4 + block.x - 1) / block.x,
               (LENGTH_FEATURE4 + block.y - 1) / block.y,
               N * LAYER4);
    maxpool_forward_batched_kernel<<<grid4, block>>>(
        d_batch_l3, d_batch_l4, N, LAYER4, LENGTH_FEATURE3, LENGTH_FEATURE4);

    dim3 grid5((LENGTH_FEATURE5 + block.x - 1) / block.x,
               (LENGTH_FEATURE5 + block.y - 1) / block.y,
               N * LAYER5);
    conv_forward_batched_kernel<<<grid5, block>>>(
        d_batch_l4, d_batch_l5,
        (float *)d_lenet->weight4_5, (float *)d_lenet->bias4_5,
        N, LAYER4, LAYER5, LENGTH_FEATURE4, LENGTH_FEATURE5);

    int fc_in = LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5;
    fc_forward_batched_kernel<<<N, OUTPUT>>>(
        d_batch_l5, d_batch_output,
        (float *)d_lenet->weight5_6, (float *)d_lenet->bias5_6,
        N, fc_in, OUTPUT);

    CUDA_CHECK(cudaGetLastError());
}

static void ClearErrorBuffersExceptOutput(int N)
{
    size_t s0 = (size_t)N * INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0 * sizeof(float);
    size_t s1 = (size_t)N * LAYER1 * LENGTH_FEATURE1 * LENGTH_FEATURE1 * sizeof(float);
    size_t s2 = (size_t)N * LAYER2 * LENGTH_FEATURE2 * LENGTH_FEATURE2 * sizeof(float);
    size_t s3 = (size_t)N * LAYER3 * LENGTH_FEATURE3 * LENGTH_FEATURE3 * sizeof(float);
    size_t s4 = (size_t)N * LAYER4 * LENGTH_FEATURE4 * LENGTH_FEATURE4 * sizeof(float);
    size_t s5 = (size_t)N * LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5 * sizeof(float);

    CUDA_CHECK(cudaMemset(d_err_input, 0, s0));
    CUDA_CHECK(cudaMemset(d_err_l1, 0, s1));
    CUDA_CHECK(cudaMemset(d_err_l2, 0, s2));
    CUDA_CHECK(cudaMemset(d_err_l3, 0, s3));
    CUDA_CHECK(cudaMemset(d_err_l4, 0, s4));
    CUDA_CHECK(cudaMemset(d_err_l5, 0, s5));
}

static void LaunchBackwardBatched(int N)
{
    dim3 block(16, 16);
    int fc_in = LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5;
    int threads_fc = 256;

    output_error_batched_kernel<<<N, OUTPUT>>>(
        d_batch_output, d_err_output, d_labels, N);

    accumulate_fc_bias_kernel<<<1, OUTPUT>>>(
        d_err_output, (float *)d_deltas->bias5_6, N, OUTPUT);

    dim3 fc_grid((fc_in + threads_fc - 1) / threads_fc, N);
    fc_backward_batched_kernel<<<fc_grid, threads_fc>>>(
        d_err_output, d_err_l5, d_batch_l5,
        (float *)d_lenet->weight5_6,
        (float *)d_deltas->weight5_6,
        N, fc_in, OUTPUT);

    dim3 convBlock(LENGTH_KERNEL, LENGTH_KERNEL);
    dim3 convGrid1(LAYER4, LAYER5);
    conv_backward_batched_kernel<<<convGrid1, convBlock>>>(
        d_batch_l4, d_err_l4, d_err_l5,
        (float *)d_lenet->weight4_5,
        (float *)d_deltas->weight4_5, (float *)d_deltas->bias4_5,
        N, LAYER4, LAYER5, LENGTH_FEATURE4, LENGTH_FEATURE5);

    dim3 poolGrid1((LENGTH_FEATURE4 + block.x - 1) / block.x,
                   (LENGTH_FEATURE4 + block.y - 1) / block.y,
                   N * LAYER4);
    maxpool_backward_batched_kernel<<<poolGrid1, block>>>(
        d_batch_l3, d_err_l4, d_err_l3, N, LAYER4, LENGTH_FEATURE3);

    int nerr3 = N * LAYER3 * LENGTH_FEATURE3 * LENGTH_FEATURE3;
    relu_grad_batched_kernel<<<(nerr3 + 255) / 256, 256>>>(
        d_err_l3, d_batch_l3, nerr3);

    dim3 convGrid2(LAYER2, LAYER3);
    conv_backward_batched_kernel<<<convGrid2, convBlock>>>(
        d_batch_l2, d_err_l2, d_err_l3,
        (float *)d_lenet->weight2_3,
        (float *)d_deltas->weight2_3, (float *)d_deltas->bias2_3,
        N, LAYER2, LAYER3, LENGTH_FEATURE2, LENGTH_FEATURE3);

    dim3 poolGrid2((LENGTH_FEATURE2 + block.x - 1) / block.x,
                   (LENGTH_FEATURE2 + block.y - 1) / block.y,
                   N * LAYER2);
    maxpool_backward_batched_kernel<<<poolGrid2, block>>>(
        d_batch_l1, d_err_l2, d_err_l1, N, LAYER2, LENGTH_FEATURE1);

    int nerr1 = N * LAYER1 * LENGTH_FEATURE1 * LENGTH_FEATURE1;
    relu_grad_batched_kernel<<<(nerr1 + 255) / 256, 256>>>(
        d_err_l1, d_batch_l1, nerr1);

    dim3 convGrid3(INPUT, LAYER1);
    conv_backward_batched_kernel<<<convGrid3, convBlock>>>(
        d_batch_input, d_err_input, d_err_l1,
        (float *)d_lenet->weight0_1,
        (float *)d_deltas->weight0_1, (float *)d_deltas->bias0_1,
        N, INPUT, LAYER1, LENGTH_FEATURE0, LENGTH_FEATURE1);

    CUDA_CHECK(cudaGetLastError());
}

static void ApplyModelUpdate(float grad_scale)
{
    int threads = 256;

    const int n1 = INPUT * LAYER1 * LENGTH_KERNEL * LENGTH_KERNEL;
    update_params_kernel<<<(n1 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight0_1, (float *)d_deltas->weight0_1, n1, ALPHA, grad_scale);

    const int n2 = LAYER2 * LAYER3 * LENGTH_KERNEL * LENGTH_KERNEL;
    update_params_kernel<<<(n2 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight2_3, (float *)d_deltas->weight2_3, n2, ALPHA, grad_scale);

    const int n3 = LAYER4 * LAYER5 * LENGTH_KERNEL * LENGTH_KERNEL;
    update_params_kernel<<<(n3 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight4_5, (float *)d_deltas->weight4_5, n3, ALPHA, grad_scale);

    const int n4 = (LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5 * LENGTH_FEATURE5) * OUTPUT;
    update_params_kernel<<<(n4 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight5_6, (float *)d_deltas->weight5_6, n4, ALPHA, grad_scale);

    const int nb1 = LAYER1;
    update_params_kernel<<<(nb1 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias0_1, (float *)d_deltas->bias0_1, nb1, ALPHA, grad_scale);

    const int nb2 = LAYER3;
    update_params_kernel<<<(nb2 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias2_3, (float *)d_deltas->bias2_3, nb2, ALPHA, grad_scale);

    const int nb3 = LAYER5;
    update_params_kernel<<<(nb3 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias4_5, (float *)d_deltas->bias4_5, nb3, ALPHA, grad_scale);

    const int nb4 = OUTPUT;
    update_params_kernel<<<(nb4 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias5_6, (float *)d_deltas->bias5_6, nb4, ALPHA, grad_scale);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void InitCUDAModel(LeNet5 *h_lenet)
{
    CUDA_CHECK(cudaMalloc((void **)&d_lenet, sizeof(LeNet5)));
    CUDA_CHECK(cudaMalloc((void **)&d_deltas, sizeof(LeNet5)));

    CUDA_CHECK(cudaMemcpy(d_lenet, h_lenet, sizeof(LeNet5), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_deltas, 0, sizeof(LeNet5)));
}

void SyncModelToHost(LeNet5 *h_lenet)
{
    CUDA_CHECK(cudaMemcpy(h_lenet, d_lenet, sizeof(LeNet5), cudaMemcpyDeviceToHost));
}

void FreeCUDAModel(void)
{
    if (d_lenet)
        CUDA_CHECK(cudaFree(d_lenet));
    if (d_deltas)
        CUDA_CHECK(cudaFree(d_deltas));
    if (d_batch_input)
    {
        CUDA_CHECK(cudaFree(d_batch_input));
        CUDA_CHECK(cudaFree(d_batch_l1));
        CUDA_CHECK(cudaFree(d_batch_l2));
        CUDA_CHECK(cudaFree(d_batch_l3));
        CUDA_CHECK(cudaFree(d_batch_l4));
        CUDA_CHECK(cudaFree(d_batch_l5));
        CUDA_CHECK(cudaFree(d_batch_output));
        CUDA_CHECK(cudaFree(d_err_input));
        CUDA_CHECK(cudaFree(d_err_l1));
        CUDA_CHECK(cudaFree(d_err_l2));
        CUDA_CHECK(cudaFree(d_err_l3));
        CUDA_CHECK(cudaFree(d_err_l4));
        CUDA_CHECK(cudaFree(d_err_l5));
        CUDA_CHECK(cudaFree(d_err_output));
    }
    if (d_labels)
        CUDA_CHECK(cudaFree(d_labels));
    if (h_pinned_batch)
        CUDA_CHECK(cudaFreeHost(h_pinned_batch));
    if (h_pinned_logits)
        CUDA_CHECK(cudaFreeHost(h_pinned_logits));

    d_lenet = NULL;
    d_deltas = NULL;
    d_batch_input = NULL;
    d_labels = NULL;
    h_pinned_batch = NULL;
    h_pinned_logits = NULL;
    h_pinned_batch_cap = 0;
    h_pinned_logits_cap = 0;
    d_labels_capacity = 0;
    current_max_batch_size = 0;
}

void Initial(LeNet5 *lenet)
{
    srand((unsigned)time(0));

    for (float *pos = (float *)lenet->weight0_1; pos < (float *)lenet->bias0_1; *pos++ = f32rand());

    for (float *pos = (float *)lenet->weight0_1; pos < (float *)lenet->weight2_3; *pos++ *= sqrtf(6.0f / (LENGTH_KERNEL * LENGTH_KERNEL * (INPUT + LAYER1))));
    for (float *pos = (float *)lenet->weight2_3; pos < (float *)lenet->weight4_5; *pos++ *= sqrtf(6.0f / (LENGTH_KERNEL * LENGTH_KERNEL * (LAYER2 + LAYER3))));
    for (float *pos = (float *)lenet->weight4_5; pos < (float *)lenet->weight5_6; *pos++ *= sqrtf(6.0f / (LENGTH_KERNEL * LENGTH_KERNEL * (LAYER4 + LAYER5))));
    for (float *pos = (float *)lenet->weight5_6; pos < (float *)lenet->bias0_1; *pos++ *= sqrtf(6.0f / (LAYER5 + OUTPUT)));
    for (float *pos = (float *)lenet->bias0_1; pos < (float *)(lenet + 1); *pos++ = 0.0f);
}

void TrainBatch_GPU(LeNet5 *lenet, image *inputs, uint8 *labels, int batchSize)
{
    (void)lenet;

    const int img_size = INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0;
    const size_t batch_input_bytes = (size_t)batchSize * (size_t)img_size * sizeof(float);

    EnsureBatchedMemory(batchSize);
    EnsureDeviceLabels(batchSize);
    EnsurePinnedHostBatch(batch_input_bytes);

    for (int b = 0; b < batchSize; ++b)
    {
        float *dst = h_pinned_batch + (size_t)b * img_size;
        for (int y = 0; y < 32; ++y)
        {
            for (int x = 0; x < 32; ++x)
                dst[y * 32 + x] = (float)inputs[b][y][x] / 255.0f;
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(d_batch_input, h_pinned_batch, batch_input_bytes,
                               cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(d_labels, labels, (size_t)batchSize * sizeof(uint8),
                               cudaMemcpyHostToDevice, 0));

    CUDA_CHECK(cudaMemset(d_deltas, 0, sizeof(LeNet5)));

    LaunchForwardBatched(batchSize);
    ClearErrorBuffersExceptOutput(batchSize);
    LaunchBackwardBatched(batchSize);

    ApplyModelUpdate(1.0f / (float)batchSize);
}

void Train_GPU(LeNet5 *lenet, image input, uint8 label)
{
    TrainBatch_GPU(lenet, (image *)input, &label, 1);
}

uint8 Predict_GPU(LeNet5 *lenet, image input, uint8 count)
{
    (void)lenet;

    const int img_size = INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0;
    EnsureBatchedMemory(1);
    EnsurePinnedHostBatch((size_t)img_size * sizeof(float));

    for (int y = 0; y < 32; ++y)
    {
        for (int x = 0; x < 32; ++x)
            h_pinned_batch[y * 32 + x] = (float)input[y][x] / 255.0f;
    }

    CUDA_CHECK(cudaMemcpyAsync(d_batch_input, h_pinned_batch,
                               (size_t)img_size * sizeof(float), cudaMemcpyHostToDevice, 0));
    LaunchForwardBatched(1);
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_output[OUTPUT];
    CUDA_CHECK(cudaMemcpy(h_output, d_batch_output, sizeof(h_output), cudaMemcpyDeviceToHost));

    uint8 result = 0;
    float maxvalue = h_output[0];
    for (uint8 i = 1; i < count; ++i)
    {
        if (h_output[i] > maxvalue)
        {
            maxvalue = h_output[i];
            result = i;
        }
    }
    return result;
}


int EvaluateTestBatched_GPU(LeNet5 *lenet, image *test_data, uint8 *test_label, int total_size)
{
    (void)lenet;

    if (total_size <= 0)
        return 0;

#define INFER_CHUNK 512
    int chunk_cap = INFER_CHUNK;
    if (chunk_cap > total_size)
        chunk_cap = total_size;
    if (chunk_cap < 1)
        chunk_cap = 1;

    EnsureBatchedMemory(chunk_cap);
    const int img_size = INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0;

    int right = 0;
    int percent = 0;

    for (int off = 0; off < total_size; off += INFER_CHUNK)
    {
        int bs = total_size - off;
        if (bs > INFER_CHUNK)
            bs = INFER_CHUNK;

        EnsurePinnedHostBatch((size_t)bs * img_size * sizeof(float));
        EnsurePinnedHostLogits((size_t)bs * OUTPUT * sizeof(float));

        for (int b = 0; b < bs; ++b)
        {
            float *dst = h_pinned_batch + (size_t)b * img_size;
            for (int y = 0; y < 32; ++y)
            {
                for (int x = 0; x < 32; ++x)
                    dst[y * 32 + x] = (float)test_data[off + b][y][x] / 255.0f;
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(d_batch_input, h_pinned_batch,
                                   (size_t)bs * img_size * sizeof(float), cudaMemcpyHostToDevice, 0));
        LaunchForwardBatched(bs);
        CUDA_CHECK(cudaMemcpyAsync(h_pinned_logits, d_batch_output,
                                   (size_t)bs * OUTPUT * sizeof(float), cudaMemcpyDeviceToHost, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int b = 0; b < bs; ++b)
        {
            float *log = h_pinned_logits + (size_t)b * OUTPUT;
            uint8 pred = 0;
            float mv = log[0];
            for (uint8 j = 1; j < OUTPUT; ++j)
            {
                if (log[j] > mv)
                {
                    mv = log[j];
                    pred = j;
                }
            }
            if (pred == test_label[off + b])
                ++right;
        }

        int done = off + bs;
        if (done * 100 / total_size > percent)
            printf("test:%2d%%\n", percent = done * 100 / total_size);
    }

#undef INFER_CHUNK
    return right;
}
