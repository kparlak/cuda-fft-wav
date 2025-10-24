#include <iostream>
#include <fstream>
#include <cstdint>
#include <vector>
#include "cuda.h"
#include "cufft.h"
#include <chrono>

#define FFT_SIZE 1024
#define BLOCK_SIZE 256

float *d_input_samples = nullptr;
float *d_output_samples = nullptr;

struct WAVHeader {
    char chunk_id[4];
    uint32_t chunk_size;
    char format[4];

    char sub_chunk1_id[4];
    uint32_t sub_chunk1_size;
    uint16_t audio_format;
    uint16_t num_channels;
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample;

    char sub_chunk2_ID[4];
    uint32_t sub_chunk2_size;
};

__global__ void applyHann(float* signal, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        signal[i] *= 0.5f * (1 - cosf(2 * M_PI * i / (N - 1)));
    }
}

__global__ void applyWindow(float* signal, const float* window, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        signal[i] *= window[i];
    }
}

void cleanup() {
    cudaFree(d_input_samples);
    cudaFree(d_output_samples);
}

int main() {
    std::ifstream file("input_data/gtr-nylon22.wav", std::ios::binary);
    if (!file) {
        std::cerr << "Failed to open file\n";
        return 1;
    }
    WAVHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(WAVHeader));

    // Read PCM data (assuming 16-bit mono)
    std::vector<int16_t> audio_data(header.sub_chunk2_size / sizeof(int16_t));
    file.read(reinterpret_cast<char*>(audio_data.data()), header.sub_chunk2_size);
    file.close();

    // Convert the 16-bit PCM samples to normalized floats for GPU processing
    std::vector<float> samples(audio_data.size());
    for (size_t i = 0; i < audio_data.size(); ++i) {
        // Normalization is done by dividing by 32768.0
        samples[i] = static_cast<float>(audio_data[i]) / 32768.0f;
    }

    // Break into two channels

    // Break into chunks of N samples

    // Allocate memory for input and output samples on GPU
    if (cudaMalloc((void**)&d_input_samples, samples.size() * sizeof(float)) != cudaSuccess) {
        std::cerr << "cudaMalloc failed: " << cudaGetLastError() << std::endl;
        cleanup();
        return -1;
    }
    if (cudaMalloc((void**)&d_output_samples, samples.size() * sizeof(float)) != cudaSuccess) {
        std::cerr << "cudaMalloc failed: " << cudaGetLastError() << std::endl;
        cleanup();
        return -1;
    }
    // Copy input samples to GPU
    if (cudaMemcpy(d_input_samples, samples.data(), samples.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::cerr << "cudaMemcpy failed: " << cudaGetLastError() << std::endl;
        cleanup();
        return -1;
    }
    // Zeroize output samples on GPU
    if (cudaMemset(d_output_samples, 0, samples.size() * sizeof(float)) != cudaSuccess) {
        std::cerr << "cudaMemcpy failed: " << cudaGetLastError() << std::endl;
        cleanup();
        return -1;
    }

    cleanup();

    return 0;
}
