#pragma once

#define LENGTH_KERNEL	5

#define LENGTH_FEATURE0	32
#define LENGTH_FEATURE1	(LENGTH_FEATURE0 - LENGTH_KERNEL + 1)
#define LENGTH_FEATURE2	(LENGTH_FEATURE1 >> 1)
#define LENGTH_FEATURE3	(LENGTH_FEATURE2 - LENGTH_KERNEL + 1)
#define	LENGTH_FEATURE4	(LENGTH_FEATURE3 >> 1)
#define LENGTH_FEATURE5	(LENGTH_FEATURE4 - LENGTH_KERNEL + 1)

#define INPUT			1
#define LAYER1			6
#define LAYER2			6
#define LAYER3			16
#define LAYER4			16
#define LAYER5			120
#define OUTPUT          10

#define ALPHA 0.001f
#define PADDING 0

typedef unsigned char uint8;
typedef uint8 image[32][32];

typedef struct LeNet5
{
    float weight0_1[INPUT][LAYER1][LENGTH_KERNEL][LENGTH_KERNEL];
    float weight2_3[LAYER2][LAYER3][LENGTH_KERNEL][LENGTH_KERNEL];
    float weight4_5[LAYER4][LAYER5][LENGTH_KERNEL][LENGTH_KERNEL];
    float weight5_6[LAYER5 * LENGTH_FEATURE5 * LENGTH_FEATURE5][OUTPUT];

    float bias0_1[LAYER1];
    float bias2_3[LAYER3];
    float bias4_5[LAYER5];
    float bias5_6[OUTPUT];
} LeNet5;

typedef struct Feature
{
    float input[INPUT][LENGTH_FEATURE0][LENGTH_FEATURE0];
    float layer1[LAYER1][LENGTH_FEATURE1][LENGTH_FEATURE1];
    float layer2[LAYER2][LENGTH_FEATURE2][LENGTH_FEATURE2];
    float layer3[LAYER3][LENGTH_FEATURE3][LENGTH_FEATURE3];
    float layer4[LAYER4][LENGTH_FEATURE4][LENGTH_FEATURE4];
    float layer5[LAYER5][LENGTH_FEATURE5][LENGTH_FEATURE5];
    float output[OUTPUT];
} Feature;

void TrainBatch_GPU(LeNet5 *lenet, image *inputs, uint8 *labels, int batchSize);
void Train_GPU(LeNet5 *lenet, image input, uint8 label);
uint8 Predict_GPU(LeNet5 *lenet, image input, uint8 count);

/* Batched inference (chunked on GPU); returns number of correct predictions. */
int EvaluateTestBatched_GPU(LeNet5 *lenet, image *test_data, uint8 *test_label, int total_size);

void Initial(LeNet5 *lenet);

void InitCUDAModel(LeNet5 *lenet);
void SyncModelToHost(LeNet5 *lenet);
void FreeCUDAModel(void);