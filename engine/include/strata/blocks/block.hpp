// include/strata/blocks/block.hpp - 计算块公共契约。
//
// 每种计算块在 blocks/<kind>/ 下平级实现，共享这里的最小描述：块种类直接复用 model::ModuleKind，
// 执行器按 graph::OpNode 的读写槽与种类选择对应块，不再在 core/layer.cpp 或 prefill.cpp 里写层内分支。
#pragma once

#include "strata/model/model.hpp"

namespace strata::blocks {

using BlockKind = model::ModuleKind;

inline const char* block_kind_name(BlockKind kind) noexcept {
    switch (kind) {
    case BlockKind::HyperConnection: return "hyper_connection";
    case BlockKind::GdnMixer: return "gdn";
    case BlockKind::QsaMixer: return "qsa";
    case BlockKind::MoeFfn: return "moe";
    case BlockKind::SharedExpert: return "shared_expert";
    case BlockKind::PleUpdate: return "ple";
    case BlockKind::Count: break;
    }
    return "unknown";
}

inline bool is_mixer(BlockKind kind) noexcept {
    return kind == BlockKind::GdnMixer || kind == BlockKind::QsaMixer;
}

/// 块内阶段标记（用于可选计时诊断，由执行器注入回调，块本身不依赖 prefill 计时器）。
enum class BlockStage : int {
    Conv = 0,
    Recurrence = 1,
    Output = 2,
    Qsa = 10,
    KvStage = 11,
    QsaIdx = 12,
    QsaSel = 13,
    QsaAttn = 14,
};

struct BlockTiming {
    void* ctx = nullptr;
    void (*mark_fn)(void*, BlockStage) = nullptr;
    void mark(BlockStage stage) const {
        if (mark_fn) mark_fn(ctx, stage);
    }
    explicit operator bool() const noexcept { return mark_fn != nullptr; }
};

}  // namespace strata::blocks
