// Matrix times column vector: C[i,0] = sum_k A[i,k] * B[k,0], N == 1.
// One workgroup per output row; lanes partition K and reduce their FP32 sums.
StructuredBuffer<float> A;
StructuredBuffer<float> B;
RWStructuredBuffer<float> C;
uniform uint M;
uniform uint N;
uniform uint K;

groupshared float partial[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID) {
    uint row = groupID.y;
    uint lane = localID.x;
    float sum = 0.0f;
    for (uint k = lane; k < K; k += 64) {
        sum += A[row * K + k] * B[k];
    }
    partial[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    // Even lanes without input elements must reach every group barrier.
    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0) C[row] = partial[0];
}
