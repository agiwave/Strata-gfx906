// 自动拆分自原 ace_launch.cpp：模块私有 ACE 内核描述符表（无全局注册表）。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/platform/runtime.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

#include "strata/ace/kernel_registry.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

extern "C" {
ace_kernel_t strata_ace_get_sampler_greedy(void);
ace_kernel_t strata_ace_get_sampler_split_part(void);
ace_kernel_t strata_ace_get_sampler_split_merge(void);
ace_kernel_t strata_ace_get_sampler_one_block(void);
ace_kernel_t strata_ace_get_sampler_greedy_merge(void);
ace_kernel_t strata_ace_get_sampler_spec_verify_merge(void);
ace_kernel_t strata_ace_get_sampler_coupled_stage(void);
ace_kernel_t strata_ace_get_sampler_coupled_penalize(void);
ace_kernel_t strata_ace_get_sampler_coupled_merge(void);
}

namespace strata { namespace ace { namespace {



struct AceSamplerGreedyArgs {
    const float* logits;
    int n_vocab;
    const int* history;
    int history_len;
    int top_k;
    float top_p;
    float min_p;
    float temperature;
    int min_keep;
    int penalty_last_n;
    float penalty_repeat;
    float penalty_freq;
    float penalty_present;
    unsigned long long seed;
    unsigned long long counter;
    int greedy;
    const float* logit_bias;
    int gumbel;
    int pmin;
    int plen;
    int* out;
};


struct AceSamplerSplitPartArgs {
    const float* logits;
    int n_vocab;
    const int* history;
    int history_len;
    int penalty_last_n;
    float penalty_repeat;
    float penalty_freq;
    float penalty_present;
    const float* logit_bias;
    int k;
    int n_blocks;
    int* cand;
};


struct AceSamplerSplitMergeArgs {
    const int* cand;
    int n_blocks;
    int n_vocab;
    float top_p;
    float min_p;
    float temperature;
    int min_keep;
    unsigned long long seed;
    unsigned long long counter;
    int gumbel;
    int k;
    int* out;
};


struct AceSamplerOneBlockArgs {
    const float* logits;
    int n_vocab;
    const int* history;
    int history_len;
    int top_k;
    float top_p;
    float min_p;
    float temperature;
    int min_keep;
    int penalty_last_n;
    float penalty_repeat;
    float penalty_freq;
    float penalty_present;
    unsigned long long seed;
    unsigned long long counter;
    const float* logit_bias;
    int gumbel;
    int* out;
};


struct AceSamplerSpecVerifyMergeArgs {
    const int* cand;
    int n_blocks;
    int n_vocab;
    float top_p;
    float min_p;
    float temperature;
    int min_keep;
    unsigned long long seed;
    unsigned long long counter;
    int k;
    int n_tokens;
    const int* dtok;
    const int* qbuf;
    int n_q;
    int* out;
    int augmented;
};


void adapt_sampler_greedy(void** args, void* scratch) {
    AceSamplerGreedyArgs* d = (AceSamplerGreedyArgs*)scratch;
    d->logits = *(const float**)args[0];
    d->n_vocab = *(const int*)args[1];
    d->history = *(const int**)args[2];
    d->history_len = *(const int*)args[3];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[4];
    d->top_k = pp->top_k;
    d->top_p = pp->top_p;
    d->min_p = pp->min_p;
    d->temperature = pp->temperature;
    d->min_keep = pp->min_keep;
    d->penalty_last_n = pp->penalty_last_n;
    d->penalty_repeat = pp->penalty_repeat;
    d->penalty_freq = pp->penalty_freq;
    d->penalty_present = pp->penalty_present;
    d->seed = pp->seed;
    d->counter = pp->counter;
    d->greedy = pp->greedy ? 1 : 0;
    d->logit_bias = pp->logit_bias;
    d->gumbel = pp->gumbel ? 1 : 0;
    d->pmin = *(const int*)args[5];
    d->plen = *(const int*)args[6];
    d->out = *(int**)args[7];
    args[0] = scratch;
}


void adapt_sampler_split_part(void** args, void* scratch) {
    AceSamplerSplitPartArgs* d = (AceSamplerSplitPartArgs*)scratch;
    d->logits = *(const float**)args[0];
    d->n_vocab = *(const int*)args[1];
    d->history = *(const int**)args[2];
    d->history_len = *(const int*)args[3];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[4];
    d->penalty_last_n = pp->penalty_last_n;
    d->penalty_repeat = pp->penalty_repeat;
    d->penalty_freq = pp->penalty_freq;
    d->penalty_present = pp->penalty_present;
    d->logit_bias = pp->logit_bias;
    d->k = *(const int*)args[5];
    d->n_blocks = *(const int*)args[6];
    d->cand = *(int* const*)args[7];
    args[0] = scratch;
}


void adapt_sampler_split_merge(void** args, void* scratch) {
    AceSamplerSplitMergeArgs* d = (AceSamplerSplitMergeArgs*)scratch;
    d->cand = *(const int* const*)args[0];
    d->n_blocks = *(const int*)args[1];
    d->n_vocab = *(const int*)args[2];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[3];
    d->top_p = pp->top_p;
    d->min_p = pp->min_p;
    d->temperature = pp->temperature;
    d->min_keep = pp->min_keep;
    d->seed = pp->seed;
    d->counter = pp->counter;
    d->gumbel = pp->gumbel ? 1 : 0;
    d->k = *(const int*)args[4];
    d->out = *(int* const*)args[5];
    args[0] = scratch;
}


void adapt_sampler_one_block(void** args, void* scratch) {
    AceSamplerOneBlockArgs* d = (AceSamplerOneBlockArgs*)scratch;
    d->logits = *(const float**)args[0];
    d->n_vocab = *(const int*)args[1];
    d->history = *(const int**)args[2];
    d->history_len = *(const int*)args[3];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[4];
    d->top_k = pp->top_k;
    d->top_p = pp->top_p;
    d->min_p = pp->min_p;
    d->temperature = pp->temperature;
    d->min_keep = pp->min_keep;
    d->penalty_last_n = pp->penalty_last_n;
    d->penalty_repeat = pp->penalty_repeat;
    d->penalty_freq = pp->penalty_freq;
    d->penalty_present = pp->penalty_present;
    d->seed = pp->seed;
    d->counter = pp->counter;
    d->logit_bias = pp->logit_bias;
    d->gumbel = pp->gumbel ? 1 : 0;
    d->out = *(int* const*)args[5];
    args[0] = scratch;
}


void adapt_sampler_spec_verify_merge(void** args, void* scratch) {
    AceSamplerSpecVerifyMergeArgs* d = (AceSamplerSpecVerifyMergeArgs*)scratch;
    d->cand = *(const int* const*)args[0];
    d->n_blocks = *(const int*)args[1];
    d->n_vocab = *(const int*)args[2];
    const strata::kernels::SamplerParams* pp = (const strata::kernels::SamplerParams*)args[3];
    d->top_p = pp->top_p;
    d->min_p = pp->min_p;
    d->temperature = pp->temperature;
    d->min_keep = pp->min_keep;
    d->seed = pp->seed;
    d->counter = pp->counter;
    d->k = *(const int*)args[4];
    d->n_tokens = *(const int*)args[5];
    d->dtok = *(const int* const*)args[6];
    d->qbuf = *(const int* const*)args[7];
    d->n_q = *(const int*)args[8];
    d->out = *(int* const*)args[9];
    d->augmented = *(const int*)args[10];
    args[0] = scratch;
}

int sampler_greedy_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (!args[0] || !args[7]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[7]) return 0;
    const int nv = *(const int*)args[1];
    if (nv <= 0) return 0;
    if (block[0] == 0) return 0;
    return 1;
}

    static const int sampler_greedy_args[1] = {(int)sizeof(AceSamplerGreedyArgs)};

    static const int sampler_split_part_args[1] = {(int)sizeof(AceSamplerSplitPartArgs)};

    static const int sampler_split_merge_args[1] = {(int)sizeof(AceSamplerSplitMergeArgs)};

    static const int sampler_one_block_args[1] = {(int)sizeof(AceSamplerOneBlockArgs)};

    static const int sampler_spec_verify_merge_args[1] = {(int)sizeof(AceSamplerSpecVerifyMergeArgs)};

    static const int sampler_coupled_stage_args[6] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int)};

    static const int sampler_coupled_penalize_args[8] = {0, (int)sizeof(int), 0, (int)sizeof(int), 0, 0, (int)sizeof(int), (int)sizeof(int)};

    static const int sampler_coupled_merge_args[16] = {0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int), 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float), 0};

    static const int sampler_greedy_merge_args[4] = {0, (int)sizeof(int), (int)sizeof(int), 0};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_sampler_greedy, ACE_DTYPE_FLOAT32, sampler_greedy_args, 1, adapt_sampler_greedy, sampler_greedy_filter, true },
    { strata_ace_get_sampler_split_part, ACE_DTYPE_FLOAT32, sampler_split_part_args, 1, adapt_sampler_split_part, nullptr, true },
    { strata_ace_get_sampler_split_merge, ACE_DTYPE_FLOAT32, sampler_split_merge_args, 1, adapt_sampler_split_merge, nullptr, true },
    { strata_ace_get_sampler_one_block, ACE_DTYPE_FLOAT32, sampler_one_block_args, 1, adapt_sampler_one_block, nullptr, true },
    { strata_ace_get_sampler_greedy_merge, ACE_DTYPE_FLOAT32, sampler_greedy_merge_args, 4, nullptr, nullptr, false },
    { strata_ace_get_sampler_spec_verify_merge, ACE_DTYPE_FLOAT32, sampler_spec_verify_merge_args, 1, adapt_sampler_spec_verify_merge, nullptr, true },
    { strata_ace_get_sampler_coupled_stage, ACE_DTYPE_FLOAT32, sampler_coupled_stage_args, 6, nullptr, nullptr, false },
    { strata_ace_get_sampler_coupled_penalize, ACE_DTYPE_FLOAT32, sampler_coupled_penalize_args, 8, nullptr, nullptr, false },
    { strata_ace_get_sampler_coupled_merge, ACE_DTYPE_FLOAT32, sampler_coupled_merge_args, 16, nullptr, nullptr, false },
};

static const DescKey kKeys[] = {
    { "sampler_greedy_kernel", "", 0 },
    { "sampler_split_part_kernel", "", 1 },
    { "sampler_split_merge_kernel", "", 2 },
    { "sampler_one_block_kernel", "", 3 },
    { "sampler_greedy_merge_kernel", "", 4 },
    { "sampler_spec_verify_merge_kernel", "", 5 },
    { "sampler_coupled_stage_kernel", "", 6 },
    { "sampler_coupled_penalize_kernel", "", 7 },
    { "sampler_coupled_merge_kernel", "", 8 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_sampler(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "sampler",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
