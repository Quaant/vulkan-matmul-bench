StructuredBuffer<float> A;
StructuredBuffer<float> B;
RWStructuredBuffer<float> C;

uniform uint M;
uniform uint N;
uniform uint K;

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 threadID : SV_DispatchThreadID) {
    uint row = threadID.x;
    uint col = threadID.y;

    if (row >= M || col >= N) {
        return;
    }

    float sum = 0.0f;

    for (uint k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }

    C[row * N + col] = sum;
}
// 1 2  3  4
// 5 6  7  8
// 9 10 11 12
// 13 14 15 16
