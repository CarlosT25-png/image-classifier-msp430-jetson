#include "lenet.h"
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <chrono>
#include <cuda_runtime.h>

#define FILE_TRAIN_IMAGE1    "data_batch_1.bin"
#define FILE_TRAIN_IMAGE2    "data_batch_2.bin"
#define FILE_TRAIN_IMAGE3    "data_batch_3.bin"
#define FILE_TRAIN_IMAGE4    "data_batch_4.bin"
#define FILE_TRAIN_IMAGE5    "data_batch_5.bin"
#define FILE_TEST_IMAGE      "test_batch.bin"
#define FILE_TRAIN_LABEL     ""
#define FILE_TEST_LABEL      ""
#define LENET_FILE           "model.dat"

#define COUNT_TRAIN          50000
#define COUNT_TEST           10000
#define COUNT_BATCH          10000

int read_data(unsigned char (*data)[32][32], unsigned char label[],
              const int count, const char data_file[], const char label_file[])
{
    FILE *fp_image = fopen(data_file, "rb");
    unsigned char buffer[3073];
    int i, j;

    (void)label_file;  // Unused, kept for interface compatibility

    if (!fp_image) return 1;

    for (i = 0; i < count; ++i)
    {
        if (fread(buffer, sizeof(buffer), 1, fp_image) != 1)
        {
            fclose(fp_image);
            return 1;
        }

        label[i] = buffer[0];

        for (j = 0; j < 1024; ++j)
        {
            int gray = ((int)buffer[1 + j] +
                        (int)buffer[1 + 1024 + j] +
                        (int)buffer[1 + 2048 + j]) / 3;
            data[i][j / 32][j % 32] = (unsigned char)gray;
        }
    }

    fclose(fp_image);
    return 0;
}

int read_train_data(unsigned char (*data)[32][32], unsigned char label[])
{
    const char *train_files[] = {
        FILE_TRAIN_IMAGE1,
        FILE_TRAIN_IMAGE2,
        FILE_TRAIN_IMAGE3,
        FILE_TRAIN_IMAGE4,
        FILE_TRAIN_IMAGE5
    };

    int i;
    for (i = 0; i < 5; ++i)
    {
        if (read_data(data + i * COUNT_BATCH,
                      label + i * COUNT_BATCH,
                      COUNT_BATCH,
                      train_files[i],
                      FILE_TRAIN_LABEL))
        {
            return 1;
        }
    }

    return 0;
}

void training(LeNet5 *lenet, image *train_data, uint8 *train_label,
              int batch_size, int total_size)
{
    for (int i = 0, percent = 0; i <= total_size - batch_size; i += batch_size)
    {
        TrainBatch_GPU(lenet, train_data + i, train_label + i, batch_size);

        if (i * 100 / total_size > percent)
        {
            printf("batchsize:%d\ttrain:%2d%%\n",
                   batch_size, percent = i * 100 / total_size);
        }
    }
}

int testing(LeNet5 *lenet, image *test_data, uint8 *test_label, int total_size)
{
    int right = 0, percent = 0;

    for (int i = 0; i < total_size; ++i)
    {
        uint8 l = test_label[i];
        int p = Predict_GPU(lenet, test_data[i], 10);
        right += (l == p);

        if (i * 100 / total_size > percent)
        {
            printf("test:%2d%%\n", percent = i * 100 / total_size);
        }
    }

    return right;
}

int save(LeNet5 *lenet, char filename[])
{
    FILE *fp = fopen(filename, "wb");
    if (!fp) return 1;

    fwrite(lenet, sizeof(LeNet5), 1, fp);
    fclose(fp);
    return 0;
}

int load(LeNet5 *lenet, char filename[])
{
    FILE *fp = fopen(filename, "rb");
    if (!fp) return 1;

    fread(lenet, sizeof(LeNet5), 1, fp);
    fclose(fp);
    return 0;
}

void foo()
{
    image *train_data = (image *)calloc(COUNT_TRAIN, sizeof(image));
    uint8 *train_label = (uint8 *)calloc(COUNT_TRAIN, sizeof(uint8));
    image *test_data = (image *)calloc(COUNT_TEST, sizeof(image));
    uint8 *test_label = (uint8 *)calloc(COUNT_TEST, sizeof(uint8));

    if (!train_data || !train_label || !test_data || !test_label)
    {
        printf("ERROR!!!\nMemory allocation failed.\n");
        free(train_data);
        free(train_label);
        free(test_data);
        free(test_label);
        system("pause");
        return;
    }

    if (read_train_data(train_data, train_label))
    {
        printf("ERROR!!!\nTraining dataset files not found! "
               "Please copy data_batch_1.bin to data_batch_5.bin to the folder containing the exe.\n");
        free(train_data);
        free(train_label);
        free(test_data);
        free(test_label);
        system("pause");
        return;
    }

    if (read_data(test_data, test_label, COUNT_TEST, FILE_TEST_IMAGE, FILE_TEST_LABEL))
    {
        printf("ERROR!!!\nTest dataset file not found! "
               "Please copy test_batch.bin to the folder containing the exe.\n");
        free(train_data);
        free(train_label);
        free(test_data);
        free(test_label);
        system("pause");
        return;
    }

    LeNet5 *lenet = (LeNet5 *)malloc(sizeof(LeNet5));
    if (!lenet)
    {
        printf("ERROR!!!\nModel memory allocation failed.\n");
        free(train_data);
        free(train_label);
        free(test_data);
        free(test_label);
        system("pause");
        return;
    }

    if (load(lenet, LENET_FILE))
        Initial(lenet);

    InitCUDAModel(lenet);

    int epoch = 50;
    int batch_size = 64;
    float best_acc = 0.0f;

    cudaDeviceSynchronize();
    auto wall_start = std::chrono::steady_clock::now();

    for (int e = 0; e < epoch; ++e)
    {
        printf("\nEpoch %d/%d\n", e + 1, epoch);

        // Train for one epoch
        training(lenet, train_data, train_label, batch_size, COUNT_TRAIN);

        cudaDeviceSynchronize();

        int right = testing(lenet, test_data, test_label, COUNT_TEST);
        float acc = 100.0f * right / COUNT_TEST;

        printf("%d/%d\n", right, COUNT_TEST);
        printf("Accuracy: %.2f%%\n", acc);

        if (acc > best_acc)
        {
            best_acc = acc;
            printf(">>> NEW BEST MODEL: %.2f%% <<<\n", best_acc);

            SyncModelToHost(lenet);
            save(lenet, (char *)LENET_FILE);
        }
    }

    cudaDeviceSynchronize();
    auto wall_end = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    printf("Total wall time (train+test x %d epochs): %.2f ms (%.2f min)\n",
           epoch, elapsed_ms, elapsed_ms / 60000.0);
    printf("Best Accuracy: %.2f%%\n", best_acc);

    FreeCUDAModel();
    free(lenet);
    free(train_data);
    free(train_label);
    free(test_data);
    free(test_label);

    system("pause");
}

int main()
{
    foo();
    return 0;
}