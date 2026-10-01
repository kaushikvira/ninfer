#pragma once
#include "ops/softmax_attention/kernels/causal/operands.h"
#include "ops/softmax_attention/kernels/causal/partition.h"

namespace ninfer::ops::detail {
void nvfp4_kv_tiled_attention(const CausalAttentionOperands&, Nvfp4KvReadView, CausalKvPartition,
                              WorkspaceArena&, cudaStream_t);
} // namespace ninfer::ops::detail
