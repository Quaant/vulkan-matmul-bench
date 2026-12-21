StructuredBuffer<float> A;
StructuredBuffer<float> B;
RWStructuredBuffer<float> C;
uniform uint M;
uniform uint N;
uniform uint K;

// 4x64 output tile without shared memory or group barriers. For M=1 this
// reduces to one output per active invocation; for M=4 each B value is reused.
[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID) {
    uint col = groupID.x * 64 + localID.x;
    uint row = groupID.y * 4;
    if (col >= N) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = 0; i < K; ++i) {
        float b = B[i * N + col];
        s0 += A[row * K + i] * b;
        if (row + 1 < M) s1 += A[(row + 1) * K + i] * b;
        if (row + 2 < M) s2 += A[(row + 2) * K + i] * b;
        if (row + 3 < M) s3 += A[(row + 3) * K + i] * b;
    }
    C[row * N + col] = s0;
    if (row + 1 < M) C[(row + 1) * N + col] = s1;
    if (row + 2 < M) C[(row + 2) * N + col] = s2;
    if (row + 3 < M) C[(row + 3) * N + col] = s3;
}
