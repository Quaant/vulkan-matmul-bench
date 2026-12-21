// Row-vector product: C[0,j] = sum_k A[0,k] * B[k,j], M == 1.
// Consecutive invocations compute consecutive columns of row-major B.
StructuredBuffer<float> A;
StructuredBuffer<float> B;
RWStructuredBuffer<float> C;
uniform uint M;
uniform uint N;
uniform uint K;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 threadID : SV_DispatchThreadID) {
    uint col = threadID.x;
    if (col >= N) return;
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        sum += A[k] * B[k * N + col];
    }
    C[col] = sum;
}
