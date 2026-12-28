// 无宿主自治窗口策略（与设备型号无关；由调用方保证专家驻留与自适应重叠条件）。
#pragma once

#include <cstdint>

namespace strata::core {

enum class PeerAutoVerdict {
    On,               ///< 所有专家均在卡上且无自适应重叠
    OnLossy,          ///< STRATA_PEER_AUTONOMOUS_LOSSY=1：允许专家不在两张卡上（有损）
    OffAdaptOverlap,  ///< STRATA_ADAPT_OVERLAP=1 开启，自治窗口不会等待其拷贝
    OffSpill,         ///< 部分专家不在两张卡上（且未开启 LOSSY）
};

/// `uncovered`: 不在两张卡上的 (layer, expert) 对数；-1 表示未知。
inline PeerAutoVerdict peer_autonomous_decide(bool adapt_overlap, bool lossy, int64_t uncovered) {
    if (adapt_overlap) return PeerAutoVerdict::OffAdaptOverlap;
    if (lossy) return PeerAutoVerdict::OnLossy;
    if (uncovered != 0) return PeerAutoVerdict::OffSpill;
    return PeerAutoVerdict::On;
}

inline bool peer_autonomous_on(PeerAutoVerdict v) {
    return v == PeerAutoVerdict::On || v == PeerAutoVerdict::OnLossy;
}

}  // namespace strata::core
