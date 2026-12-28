// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata 通过 framework 模型绑定表与统一 ModuleInterface 支持多个模型族；
// 当前二进制实际链接的根模块决定 `model_family_runs` 的结果，
// 已识别但未链接的模型族由 `model_family_not_supported` 明确拒绝，不会被误跑。
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Qwen35Dense, ///< Qwen3.5 dense (e.g. 0.8B): plain pre-norm residual, dense FFN, GDN + full attention, nextn MTP block
    Hy4Flash,     ///< Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool + 4-Module Engram + 5L DFly2)
    Inkling2Loop, ///< Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24->48 Looped MoE + SITU + AttnRes + ShortConv + DSpark)
    Ling32Air,    ///< inclusionAI Ling-3.2-Air 100B-A6B (35 KDA + 7 absorbed MLA, 40 x 512-expert ALF-LB MoE with FWHT-128 slabs, .strata v1.1)
    MuseGlimmer,  ///< Meta Muse Glimmer 30B / 1.5-30B (dense 52-layer hybrid sliding/full attention + QK-norm + logit softcap)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "qwen35") return ModelFamily::Qwen35Dense;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "inkling2" || arch == "inkling2_loop" || arch == "inkling2_loop_text") return ModelFamily::Inkling2Loop;
    // Ling-3.2-Air's Section 0 names no top-level "arch": config.model_type is bailing_moe_v3_vl and strata_family bailing_moe_v3
    if (arch == "bailing_moe_v3" || arch == "bailing_moe_v3_vl" || arch == "bailing_moe_v3_vision" || arch == "ling_3_2_air") return ModelFamily::Ling32Air;
    if (arch == "muse-glimmer" || arch == "muse_glimmer") return ModelFamily::MuseGlimmer;
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Qwen35Dense:
        return "qwen35";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Inkling2Loop:
        return "inkling2_loop";
    case ModelFamily::Ling32Air:
        return "bailing_moe_v3";
    case ModelFamily::MuseGlimmer:
        return "muse-glimmer";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Qwen35Dense:
        return "Qwen3.5 (dense)";
    case ModelFamily::Hy4Flash:
        return "Tencent Hy4-Flash";
    case ModelFamily::Inkling2Loop:
        return "Thinking Machines Inkling 2 Mini";
    case ModelFamily::Ling32Air:
        return "Ling-3.2-Air";
    case ModelFamily::MuseGlimmer:
        return "Muse Glimmer";
    default:
        return "an unknown model";
    }
}

/// 当前构建是否链接了可运行该模型族的根模块（由 framework 模型绑定表决定）。
bool model_family_runs(ModelFamily f);

/// The refusal for a recognised family the engine does not run (empty when it runs it).
std::string model_family_not_supported(ModelFamily f);

/// 当前构建可运行的 GGUF 架构清单（每行一个，与 `strata --families` 同源）。
std::string model_family_runnable_list();

}  // namespace strata
