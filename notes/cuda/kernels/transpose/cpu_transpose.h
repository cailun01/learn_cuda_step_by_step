// cpu transpose

void cpu_transpose(const float* idata, float* odata, int M, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            odata[j * M + i] = idata[i * N + j];
        }
    }
}