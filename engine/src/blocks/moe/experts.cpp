#include "strata/blocks/moe/experts.hpp"

#include "strata/blocks/moe/block.hpp"
#include "strata/prefill/moe_fp4_tc.hpp"
#include "strata/prefill/moe_fp8_mxf_tc.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <optional>

namespace strata::blocks {

bool moe_experts_batch(MoeExpertsBatchArgs& a) {
    const int64_t T_tot = a.T;
    const int64_t N = a.N;
    const auto NE = static_cast<int>(a.NE);
    const auto K = static_cast<int>(a.K);
    const strata::prefill::fused::NativeGeom ng{a.gu_type, a.d_type, a.gu_row, a.d_row, a.up_off, a.down_off};
    const bool fp4_l = a.tail_off == 0 && a.gu_type == static_cast<int>(strata::quant::Type::NVFP4) &&
                       a.d_type == static_cast<int>(strata::quant::Type::NVFP4) && strata::prefill::fp4_tc::wanted();
    const bool fp8_l = !fp4_l && a.tail_off == 0 && strata::prefill::fp8_mxf_tc::wanted(a.gu_type, a.d_type);
    if (fp4_l)
        strata::prefill::fp4_tc::quantize_act(a.mixed, T_tot, N, a.Xq, a.cs);
    else if (fp8_l)
        strata::prefill::fp8_mxf_tc::quantize_act(a.mixed, T_tot, N, a.Xq, a.cs);
    else
        strata::prefill::fused::quantize_act_native(a.mixed, T_tot, N, a.Xq, a.cs);
    strata::prefill::fused::group(a.ids, T_tot * K, K, NE, a.GU, a.slot_dev, a.src_dev, a.cs);
    const bool wide_b = !fp4_l && !fp8_l && a.pf_batch > strata::prefill::fused::kMaxBatch &&
                       strata::prefill::fused::native_wide();
    const int per_launch = wide_b ? a.pf_batch : std::min(a.pf_batch, strata::prefill::fused::kMaxBatch);
    const int max_stream_batch = a.ring >= 2 ? std::max(1, a.ring / 2) : 1;
    for (int32_t e = 0; e < NE;) {
        strata::prefill::fused::Batch b;
        std::optional<strata::prefill::fused::WideBatch> wb;
        if (wide_b) wb.emplace();
        const uint8_t** blob = wb ? wb->blob : b.blob;
        b.e0 = static_cast<int>(e);
        int staged_in_batch[strata::prefill::fused::kBatchRoom];
        int n_staged = 0;
        for (; e < NE && e - b.e0 < per_launch; ++e) {
            const int32_t res = a.host_res[static_cast<size_t>(e)];
            if (res >= 0) {
                blob[e - b.e0] = a.cache->device_slot(res);
                ++a.experts_resident;
            } else {
                if (n_staged >= max_stream_batch) break;
                const int slot = a.ring_cursor % a.ring;
                ++a.ring_cursor;
                if (a.stage_live[slot]) strata::rt::stream_wait_event(a.copy, a.used[a.used_of[slot]], 0);
                const uint8_t* hblob = a.src->blob_stable(a.layer, e);
                if (hblob == nullptr) {
                    a.err = "prefill (suffix batch): missing expert blob";
                    return false;
                }
                if (strata::rt::memcpy_async(a.stage_dev[slot], hblob, a.blob_bytes, strata::rt::CopyHostToDevice,
                                             a.copy) != strata::rt::Ok ||
                    strata::rt::event_record(a.copied[slot], a.copy) != strata::rt::Ok) {
                    a.err = "prefill (suffix batch): expert staging copy failed";
                    return false;
                }
                a.copy_used = true;
                a.stage_live[slot] = true;
                blob[e - b.e0] = a.stage_dev[slot];
                staged_in_batch[n_staged++] = slot;
                ++a.experts_streamed;
            }
        }
        b.e1 = static_cast<int>(e);
        if (n_staged > 0) strata::rt::stream_wait_event(a.cs, a.copied[staged_in_batch[n_staged - 1]], 0);
        if (fp4_l) {
            strata::prefill::fp4_tc::experts(b, ng, NE, T_tot * K, a.GU, a.Xq, a.src_dev, a.H, a.Dm, a.cs);
        } else if (fp8_l) {
            strata::prefill::fp8_mxf_tc::want_dm_f16(false);
            strata::prefill::fp8_mxf_tc::experts(b, ng, NE, T_tot * K, a.GU, a.Xq, a.src_dev, a.H, a.Dm, a.cs);
        } else {
            strata::prefill::fused::want_dm_f16(false);
            strata::prefill::fused::p1a_input(nullptr, 0);
            if (wb) {
                wb->e0 = b.e0;
                wb->e1 = b.e1;
                strata::prefill::fused::experts_native(*wb, ng, NE, T_tot * K, a.GU, a.Xq, a.src_dev, a.H, a.Dm,
                                                       a.cs);
            } else {
                strata::prefill::fused::experts_native(b, ng, NE, T_tot * K, a.GU, a.Xq, a.src_dev, a.H, a.Dm, a.cs);
            }
        }
        for (int si = 0; si < n_staged; ++si) {
            strata::rt::event_record(a.used[staged_in_batch[si]], a.cs);
            a.used_of[staged_in_batch[si]] = staged_in_batch[si];
        }
    }
    // Exact k=0..K-1 routing-slot combine order (0-ULP bit-identical to run_impl).
    MoeCombineArgs ca;
    ca.parts = a.Dm;
    ca.slot = a.slot_dev;
    ca.weights = a.weights;
    ca.shared = a.shared;
    ca.shared_gate = a.shared_gate;
    ca.out = a.out;
    ca.T = T_tot;
    ca.stream = a.cs;
    moe_combine_batch(ca);
    return true;
}

}  // namespace strata::blocks
