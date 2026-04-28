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
static Feature *d_features = NULL;
static Feature *d_errors = NULL;

static float f32rand()
{
    return ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
}

void InitCUDAModel(LeNet5 *h_lenet)
{
    CUDA_CHECK(cudaMalloc((void **)&d_lenet, sizeof(LeNet5)));
    CUDA_CHECK(cudaMalloc((void **)&d_deltas, sizeof(LeNet5)));
    CUDA_CHECK(cudaMalloc((void **)&d_features, sizeof(Feature)));
    CUDA_CHECK(cudaMalloc((void **)&d_errors, sizeof(Feature)));

    CUDA_CHECK(cudaMemcpy(d_lenet, h_lenet, sizeof(LeNet5), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_deltas, 0, sizeof(LeNet5)));
    CUDA_CHECK(cudaMemset(d_features, 0, sizeof(Feature)));
    CUDA_CHECK(cudaMemset(d_errors, 0, sizeof(Feature)));
}

void SyncModelToHost(LeNet5 *h_lenet)
{
    CUDA_CHECK(cudaMemcpy(h_lenet, d_lenet, sizeof(LeNet5), cudaMemcpyDeviceToHost));
}

void FreeCUDAModel(void)
{
    if (d_lenet) cudaFree(d_lenet);
    if (d_deltas) cudaFree(d_deltas);
    if (d_features) cudaFree(d_features);
    if (d_errors) cudaFree(d_errors);

    d_lenet = NULL;
    d_deltas = NULL;
    d_features = NULL;
    d_errors = NULL;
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

__global__ void conv_forward_kernel(
    const float *input,
    float *output,
    const float *weight,
    const float *bias,
    int in_ch,
    int out_ch,
    int in_side,
    int out_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int oc = blockIdx.z;

    if (x < out_side && y < out_side && oc < out_ch)
    {
        float sum = 0.0f;
        for (int ic = 0; ic < in_ch; ++ic)
        {
            for (int ky = 0; ky < LENGTH_KERNEL; ++ky)
            {
                for (int kx = 0; kx < LENGTH_KERNEL; ++kx)
                {
                    int in_idx = ic * in_side * in_side + (y + ky) * in_side + (x + kx);
                    int w_idx  = ((ic * out_ch + oc) * LENGTH_KERNEL + ky) * LENGTH_KERNEL + kx;
                    sum += input[in_idx] * weight[w_idx];
                }
            }
        }
        output[oc * out_side * out_side + y * out_side + x] = fmaxf(0.0f, sum + bias[oc]);
    }
}

__global__ void maxpool_forward_kernel(
    const float *input,
    float *output,
    int channels,
    int in_side,
    int out_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;

    if (x < out_side && y < out_side && c < channels)
    {
        int in_x = x * 2;
        int in_y = y * 2;
        float m = input[c * in_side * in_side + in_y * in_side + in_x];

        for (int dy = 0; dy < 2; ++dy)
        {
            for (int dx = 0; dx < 2; ++dx)
            {
                float v = input[c * in_side * in_side + (in_y + dy) * in_side + (in_x + dx)];
                if (v > m) m = v;
            }
        }
        output[c * out_side * out_side + y * out_side + x] = m;
    }
}

/* old version
__global__ void fc_forward_kernel(
    const float *input,
    float *output,
    const float *weight,
    const float *bias,
    int in_len,
    int out_len)
{
    int o = threadIdx.x;
    if (o < out_len)
    {
        float sum = 0.0f;
        for (int i = 0; i < in_len; ++i)
        {
            sum += input[i] * weight[i * out_len + o];
        }
        output[o] = sum + bias[o];
    }
}
*/

// modified for bonus: optimized FC forward using parallel reduction
__global__ void fc_forward_kernel_opt(
    const float *input,
    float *output,
    const float *weight,
    const float *bias,
    int in_len,
    int out_len)
{
    int o = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float partial_sum[256];

    float local_sum = 0.0f;

    for (int i = tid; i < in_len; i += blockDim.x)
    {
        local_sum += input[i] * weight[i * out_len + o];
    }

    partial_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            partial_sum[tid] += partial_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        output[o] = partial_sum[0] + bias[o];
    }
}

__global__ void output_error_kernel(const float *output, float *err, int label)
{
    int i = threadIdx.x;
    if (i < OUTPUT)
    {
        float target = (i == label) ? 1.0f : 0.0f;
        err[i] = output[i] - target;
    }
}

__global__ void fc_backward_kernel(
    const float *errors_next,
    float *errors_curr,
    const float *features_curr,
    const float *weights,
    float *deltas_w,
    float *deltas_b,
    int in_len,
    int out_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < in_len)
    {
        float err = 0.0f;
        for (int j = 0; j < out_len; ++j)
        {
            err += errors_next[j] * weights[i * out_len + j];
            deltas_w[i * out_len + j] += features_curr[i] * errors_next[j];
        }

        errors_curr[i] = err * (features_curr[i] > 0.0f ? 1.0f : 0.0f);
    }

    if (blockIdx.x == 0 && threadIdx.x < out_len)
    {
        deltas_b[threadIdx.x] = errors_next[threadIdx.x];
    }
}

__global__ void maxpool_backward_kernel(
    const float *input_features,
    const float *output_errors,
    float *input_errors,
    int channels,
    int in_side)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    int out_side = in_side / 2;

    if (x < out_side && y < out_side && c < channels)
    {
        int max_x = 0, max_y = 0;
        float max_v = -1e10f;

        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                float v = input_features[c * in_side * in_side + (y * 2 + i) * in_side + (x * 2 + j)];
                if (v > max_v)
                {
                    max_v = v;
                    max_y = y * 2 + i;
                    max_x = x * 2 + j;
                }
            }
        }

        input_errors[c * in_side * in_side + max_y * in_side + max_x] =
            output_errors[c * out_side * out_side + y * out_side + x];
    }
}

__global__ void conv_backward_kernel(
    const float *in_features,
    float *in_errors,
    const float *out_errors,
    const float *weights,
    float *deltas_w,
    float *deltas_b,
    int in_ch,
    int out_ch,
    int in_side,
    int out_side)
{
    int kx = threadIdx.x;
    int ky = threadIdx.y;
    int ic = blockIdx.x;
    int oc = blockIdx.y;

    if (ic < in_ch && oc < out_ch && kx < LENGTH_KERNEL && ky < LENGTH_KERNEL)
    {
        float dw = 0.0f;

        for (int y = 0; y < out_side; ++y)
        {
            for (int x = 0; x < out_side; ++x)
            {
                float oe = out_errors[oc * out_side * out_side + y * out_side + x];
                dw += in_features[ic * in_side * in_side + (y + ky) * in_side + (x + kx)] * oe;
            }
        }

        deltas_w[((ic * out_ch + oc) * 25) + ky * 5 + kx] += dw;

        if (ic == 0 && kx == 0 && ky == 0)
        {
            float db = 0.0f;
            for (int y = 0; y < out_side; ++y)
            {
                for (int x = 0; x < out_side; ++x)
                {
                    db += out_errors[oc * out_side * out_side + y * out_side + x];
                }
            }
            atomicAdd(&deltas_b[oc], db);
        }

        for (int y = 0; y < out_side; ++y)
        {
            for (int x = 0; x < out_side; ++x)
            {
                float oe = out_errors[oc * out_side * out_side + y * out_side + x];
                int in_y = y + ky;
                int in_x = x + kx;

                atomicAdd(
                    &in_errors[ic * in_side * in_side + in_y * in_side + in_x],
                    oe * weights[((ic * out_ch + oc) * 25) + ky * 5 + kx]
                );
            }
        }
    }
}

__global__ void relu_grad_inplace_kernel(float *errors, const float *features, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        errors[i] *= (features[i] > 0.0f ? 1.0f : 0.0f);
    }
}

__global__ void update_params_kernel(float *param, const float *grad, int n, float lr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        param[i] -= lr * grad[i];
    }
}

uint8 Predict_GPU(LeNet5 *lenet, image input, uint8 count)
{
    (void)lenet;

    CUDA_CHECK(cudaMemset(d_features, 0, sizeof(Feature)));

    float h_input[INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0] = {0};
    for (int y = 0; y < 32; ++y)
    {
        for (int x = 0; x < 32; ++x)
        {
            h_input[y * 32 + x] = (float)input[y][x] / 255.0f;
        }
    }

    CUDA_CHECK(cudaMemcpy(d_features->input, h_input, sizeof(h_input), cudaMemcpyHostToDevice));

    dim3 block(32, 8); // modified for bonus: tuned block size

    // modified for bonus: grid now matches block.x/block.y
    dim3 grid1((LENGTH_FEATURE1 + block.x - 1) / block.x,
               (LENGTH_FEATURE1 + block.y - 1) / block.y,
               LAYER1);
    conv_forward_kernel<<<grid1, block>>>(
        (float *)d_features->input,
        (float *)d_features->layer1,
        (float *)d_lenet->weight0_1,
        (float *)d_lenet->bias0_1,
        INPUT, LAYER1, LENGTH_FEATURE0, LENGTH_FEATURE1);

    dim3 grid2((LENGTH_FEATURE2 + block.x - 1) / block.x,
               (LENGTH_FEATURE2 + block.y - 1) / block.y,
               LAYER2);
    maxpool_forward_kernel<<<grid2, block>>>(
        (float *)d_features->layer1,
        (float *)d_features->layer2,
        LAYER2, LENGTH_FEATURE1, LENGTH_FEATURE2);

    dim3 grid3((LENGTH_FEATURE3 + block.x - 1) / block.x,
               (LENGTH_FEATURE3 + block.y - 1) / block.y,
               LAYER3);
    conv_forward_kernel<<<grid3, block>>>(
        (float *)d_features->layer2,
        (float *)d_features->layer3,
        (float *)d_lenet->weight2_3,
        (float *)d_lenet->bias2_3,
        LAYER2, LAYER3, LENGTH_FEATURE2, LENGTH_FEATURE3);

    dim3 grid4((LENGTH_FEATURE4 + block.x - 1) / block.x,
               (LENGTH_FEATURE4 + block.y - 1) / block.y,
               LAYER4);
    maxpool_forward_kernel<<<grid4, block>>>(
        (float *)d_features->layer3,
        (float *)d_features->layer4,
        LAYER4, LENGTH_FEATURE3, LENGTH_FEATURE4);

    dim3 grid5((LENGTH_FEATURE5 + block.x - 1) / block.x,
               (LENGTH_FEATURE5 + block.y - 1) / block.y,
               LAYER5);
    conv_forward_kernel<<<grid5, block>>>(
        (float *)d_features->layer4,
        (float *)d_features->layer5,
        (float *)d_lenet->weight4_5,
        (float *)d_lenet->bias4_5,
        LAYER4, LAYER5, LENGTH_FEATURE4, LENGTH_FEATURE5);

    fc_forward_kernel_opt<<<OUTPUT, 256>>>(
        (float *)d_features->layer5,
        (float *)d_features->output,
        (float *)d_lenet->weight5_6,
        (float *)d_lenet->bias5_6,
        LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5,
        OUTPUT);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float h_output[OUTPUT];
    CUDA_CHECK(cudaMemcpy(h_output, d_features->output, sizeof(h_output), cudaMemcpyDeviceToHost));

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

void Train_GPU(LeNet5 *lenet, image input, uint8 label)
{
    (void)lenet;

    CUDA_CHECK(cudaMemset(d_features, 0, sizeof(Feature)));
    CUDA_CHECK(cudaMemset(d_errors, 0, sizeof(Feature)));
    CUDA_CHECK(cudaMemset(d_deltas, 0, sizeof(LeNet5)));

    float h_input[INPUT * LENGTH_FEATURE0 * LENGTH_FEATURE0] = {0};
    for (int y = 0; y < 32; ++y)
    {
        for (int x = 0; x < 32; ++x)
        {
            h_input[y * 32 + x] = (float)input[y][x] / 255.0f;
        }
    }

    CUDA_CHECK(cudaMemcpy(d_features->input, h_input, sizeof(h_input), cudaMemcpyHostToDevice));

    dim3 block(32, 8); // modified for bonus: tuned block size

    // modified for bonus: grid now matches block.x/block.y
    dim3 grid1((LENGTH_FEATURE1 + block.x - 1) / block.x,
               (LENGTH_FEATURE1 + block.y - 1) / block.y,
               LAYER1);
    conv_forward_kernel<<<grid1, block>>>(
        (float *)d_features->input,
        (float *)d_features->layer1,
        (float *)d_lenet->weight0_1,
        (float *)d_lenet->bias0_1,
        INPUT, LAYER1, LENGTH_FEATURE0, LENGTH_FEATURE1);

    dim3 grid2((LENGTH_FEATURE2 + block.x - 1) / block.x,
               (LENGTH_FEATURE2 + block.y - 1) / block.y,
               LAYER2);
    maxpool_forward_kernel<<<grid2, block>>>(
        (float *)d_features->layer1,
        (float *)d_features->layer2,
        LAYER2, LENGTH_FEATURE1, LENGTH_FEATURE2);

    dim3 grid3((LENGTH_FEATURE3 + block.x - 1) / block.x,
               (LENGTH_FEATURE3 + block.y - 1) / block.y,
               LAYER3);
    conv_forward_kernel<<<grid3, block>>>(
        (float *)d_features->layer2,
        (float *)d_features->layer3,
        (float *)d_lenet->weight2_3,
        (float *)d_lenet->bias2_3,
        LAYER2, LAYER3, LENGTH_FEATURE2, LENGTH_FEATURE3);

    dim3 grid4((LENGTH_FEATURE4 + block.x - 1) / block.x,
               (LENGTH_FEATURE4 + block.y - 1) / block.y,
               LAYER4);
    maxpool_forward_kernel<<<grid4, block>>>(
        (float *)d_features->layer3,
        (float *)d_features->layer4,
        LAYER4, LENGTH_FEATURE3, LENGTH_FEATURE4);

    dim3 grid5((LENGTH_FEATURE5 + block.x - 1) / block.x,
               (LENGTH_FEATURE5 + block.y - 1) / block.y,
               LAYER5);
    conv_forward_kernel<<<grid5, block>>>(
        (float *)d_features->layer4,
        (float *)d_features->layer5,
        (float *)d_lenet->weight4_5,
        (float *)d_lenet->bias4_5,
        LAYER4, LAYER5, LENGTH_FEATURE4, LENGTH_FEATURE5);

    fc_forward_kernel_opt<<<OUTPUT, 256>>>(
        (float *)d_features->layer5,
        (float *)d_features->output,
        (float *)d_lenet->weight5_6,
        (float *)d_lenet->bias5_6,
        LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5,
        OUTPUT);

    output_error_kernel<<<1, OUTPUT>>>(
        (float *)d_features->output,
        (float *)d_errors->output,
        label);

    int fc_in = LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5;
    int threads_fc = 256;
    fc_backward_kernel<<<(fc_in + threads_fc - 1) / threads_fc, threads_fc>>>(
        (float *)d_errors->output,
        (float *)d_errors->layer5,
        (float *)d_features->layer5,
        (float *)d_lenet->weight5_6,
        (float *)d_deltas->weight5_6,
        (float *)d_deltas->bias5_6,
        fc_in,
        OUTPUT);

    dim3 convBlock(5, 5);

    dim3 convGrid1(LAYER4, LAYER5);
    conv_backward_kernel<<<convGrid1, convBlock>>>(
        (float *)d_features->layer4,
        (float *)d_errors->layer4,
        (float *)d_errors->layer5,
        (float *)d_lenet->weight4_5,
        (float *)d_deltas->weight4_5,
        (float *)d_deltas->bias4_5,
        LAYER4, LAYER5, LENGTH_FEATURE4, LENGTH_FEATURE5);

    dim3 poolGrid1((LENGTH_FEATURE4 + block.x - 1) / block.x,
                   (LENGTH_FEATURE4 + block.y - 1) / block.y,
                   LAYER4); // modified for bonus
    maxpool_backward_kernel<<<poolGrid1, block>>>(
        (float *)d_features->layer3,
        (float *)d_errors->layer4,
        (float *)d_errors->layer3,
        LAYER4,
        LENGTH_FEATURE3);

    int nerr3 = LAYER3 * LENGTH_FEATURE3 * LENGTH_FEATURE3;
    relu_grad_inplace_kernel<<<(nerr3 + 255) / 256, 256>>>(
        (float *)d_errors->layer3,
        (float *)d_features->layer3,
        nerr3);

    dim3 convGrid2(LAYER2, LAYER3);
    conv_backward_kernel<<<convGrid2, convBlock>>>(
        (float *)d_features->layer2,
        (float *)d_errors->layer2,
        (float *)d_errors->layer3,
        (float *)d_lenet->weight2_3,
        (float *)d_deltas->weight2_3,
        (float *)d_deltas->bias2_3,
        LAYER2, LAYER3, LENGTH_FEATURE2, LENGTH_FEATURE3);

    dim3 poolGrid2((LENGTH_FEATURE2 + block.x - 1) / block.x,
                   (LENGTH_FEATURE2 + block.y - 1) / block.y,
                   LAYER2); // modified for bonus
    maxpool_backward_kernel<<<poolGrid2, block>>>(
        (float *)d_features->layer1,
        (float *)d_errors->layer2,
        (float *)d_errors->layer1,
        LAYER2,
        LENGTH_FEATURE1);

    int nerr1 = LAYER1 * LENGTH_FEATURE1 * LENGTH_FEATURE1;
    relu_grad_inplace_kernel<<<(nerr1 + 255) / 256, 256>>>(
        (float *)d_errors->layer1,
        (float *)d_features->layer1,
        nerr1);

    dim3 convGrid3(INPUT, LAYER1);
    conv_backward_kernel<<<convGrid3, convBlock>>>(
        (float *)d_features->input,
        (float *)d_errors->input,
        (float *)d_errors->layer1,
        (float *)d_lenet->weight0_1,
        (float *)d_deltas->weight0_1,
        (float *)d_deltas->bias0_1,
        INPUT, LAYER1, LENGTH_FEATURE0, LENGTH_FEATURE1);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int threads = 256;

    int n1 = sizeof(d_lenet->weight0_1) / sizeof(float);
    update_params_kernel<<<(n1 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight0_1, (float *)d_deltas->weight0_1, n1, ALPHA);

    int n2 = sizeof(d_lenet->weight2_3) / sizeof(float);
    update_params_kernel<<<(n2 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight2_3, (float *)d_deltas->weight2_3, n2, ALPHA);

    int n3 = sizeof(d_lenet->weight4_5) / sizeof(float);
    update_params_kernel<<<(n3 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight4_5, (float *)d_deltas->weight4_5, n3, ALPHA);

    int n4 = sizeof(d_lenet->weight5_6) / sizeof(float);
    update_params_kernel<<<(n4 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->weight5_6, (float *)d_deltas->weight5_6, n4, ALPHA);

    int nb1 = sizeof(d_lenet->bias0_1) / sizeof(float);
    update_params_kernel<<<(nb1 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias0_1, (float *)d_deltas->bias0_1, nb1, ALPHA);

    int nb2 = sizeof(d_lenet->bias2_3) / sizeof(float);
    update_params_kernel<<<(nb2 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias2_3, (float *)d_deltas->bias2_3, nb2, ALPHA);

    int nb3 = sizeof(d_lenet->bias4_5) / sizeof(float);
    update_params_kernel<<<(nb3 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias4_5, (float *)d_deltas->bias4_5, nb3, ALPHA);

    int nb4 = sizeof(d_lenet->bias5_6) / sizeof(float);
    update_params_kernel<<<(nb4 + threads - 1) / threads, threads>>>(
        (float *)d_lenet->bias5_6, (float *)d_deltas->bias5_6, nb4, ALPHA);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

void TrainBatch_GPU(LeNet5 *lenet, image *inputs, uint8 *labels, int batchSize)
{
    for (int i = 0; i < batchSize; ++i)
    {
        Train_GPU(lenet, inputs[i], labels[i]);
    }
}