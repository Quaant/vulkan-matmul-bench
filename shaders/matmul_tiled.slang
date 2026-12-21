StructuredBuffer<float> A;
StructuredBuffer<float> B;
RWStructuredBuffer<float> C;

uniform uint M;
uniform uint N;
uniform uint K;

// Android builds use stride 16 to match the original Android baseline.
#ifndef MATMUL_TILE_STRIDE
#define MATMUL_TILE_STRIDE 17
#endif
groupshared float tileA[16][MATMUL_TILE_STRIDE];
groupshared float tileB[16][MATMUL_TILE_STRIDE];

[shader("compute")]
[numthreads(16, 16, 1)]
void computeMain(uint3 threadID: SV_DispatchThreadID, uint3 localID: SV_GroupThreadID) {
    uint col = threadID.x;
    uint row = threadID.y;
    uint lx = localID.x;
    uint ly = localID.y;
    float sum = 0.0f;

    for (uint kBase = 0; kBase < K; kBase += 16) {
        uint aCol = kBase + lx;
        uint bRow = kBase + ly;

        tileA[ly][lx] = row < M && aCol < K ? A[row * K + aCol] : 0.0f;
        tileB[ly][lx] = bRow < K && col < N ? B[bRow * N + col] : 0.0f;

        GroupMemoryBarrierWithGroupSync();

        for (uint i = 0; i < 16; ++i) {
            sum += tileA[ly][i] * tileB[i][lx];
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
