// include/strata/platform/device_plan.hpp - 通用多设备拓扑与放置求解（纯宿主、无全局状态）。
//
// 所有可放置资源（dense 层权重、专家权重、PLE 表、KV）都由同一套设备拓扑和预算求解：
// 不存在为 PLE/专家/层单独写的 if-else 设备选择逻辑。调用方只提供设备能力/容量和资源字节数，
// 求解器按设备优先级（hot -> warm -> cold -> host CPU/RAM）输出 owner 表；运行期执行器根据
// owner 选择对应设备提供者（本机 GPU、同进程 peer GPU、CPU host、RAM/file tier）。
#pragma once

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

enum class DeviceKind : std::uint8_t {
    Accelerator,       // 本机 ACE 加速器（GPU）
    PeerAccelerator,   // 同进程/PCIe peer 加速器（冷 GPU，可由 ACE 跨后端执行）
    HostCpu,           // 宿主机 CPU（PLE 表读取/CPU 专家池）
    HostRam,           // 宿主机 RAM/文件回退层（不可计算，仅数据驻留）
};

inline const char* device_kind_name(DeviceKind k) {
    switch (k) {
    case DeviceKind::Accelerator: return "accelerator";
    case DeviceKind::PeerAccelerator: return "peer-accelerator";
    case DeviceKind::HostCpu: return "host-cpu";
    case DeviceKind::HostRam: return "host-ram";
    }
    return "unknown";
}

enum class PlacementMode : std::uint8_t {
    Auto,            // 由资源尺寸和拓扑自动选择
    Single,          // 单设备
    LayerSplit,      // 分层流水/层所有权切分
    TensorShard,     // 张量分片（需要 collective 支持）
    ExpertHotCold,   // 专家热/冷分层（含 peer/CPU 溢出）
    Hybrid,          // 层切分 + 专家热冷混合
};

inline const char* placement_mode_name(PlacementMode m) {
    switch (m) {
    case PlacementMode::Auto: return "auto";
    case PlacementMode::Single: return "single";
    case PlacementMode::LayerSplit: return "layer-split";
    case PlacementMode::TensorShard: return "tensor-shard";
    case PlacementMode::ExpertHotCold: return "expert-hot-cold";
    case PlacementMode::Hybrid: return "hybrid";
    }
    return "unknown";
}

/// PLE 作为普通资源参与求解时的策略选项（不是设备特判）。
enum class PlePlacementPolicy : std::uint8_t {
    LatencyFirst,        ///< 与 dense 层一起优先放置，再放专家
    CapacityFirst,       ///< 先放专家，再用剩余容量放 PLE
    HostOnExpertSpill,   ///< 专家溢出到非加速器时优先把 PLE 放宿主 CPU（保护 GPU 专家容量）
};

struct DeviceCapabilities {
    std::string name;
    DeviceKind kind = DeviceKind::Accelerator;
    int runtime_ordinal = -1;       ///< ACE 设备序号；非本机 GPU 与 host 为 -1
    int peer_id = -1;               ///< peer 设备标识；非 peer 为 -1
    bool compute = true;            ///< 能执行计算
    bool holds_layers = true;       ///< 可承载 dense 层权重与计算
    bool holds_experts = true;      ///< 可承载并计算专家权重
    bool holds_ple = true;          ///< 提供 PLE 行读取/解码服务
    bool holds_kv = true;           ///< 可承载 KV/会话状态
    bool supports_collective = true;///< 支持张量分片所需的跨设备归约/通信
    std::uint64_t total_bytes = 0;  ///< 可用于模型资源的容量（0 视为不可用，除非 HostCpu 显式设置）
    std::uint64_t reserved_bytes = 0; ///< 运行时/上下文等预留
    double bandwidth_bytes_per_sec = 0;
    int compute_units = 0;          ///< CU/SM 数（CPU 为可用核心参考值）
    int warp_size = 0;              ///< 波前/线程束宽度
    int clock_rate_khz = 0;
    int memory_bus_width = 0;
    double compute_score = 0.0;     ///< 由 runtime 能力快照填充的性能估算
    double bandwidth_score = 0.0;   ///< 由 runtime 能力快照填充的带宽估算

    std::uint64_t usable_bytes() const {
        return total_bytes > reserved_bytes ? total_bytes - reserved_bytes : 0;
    }
    bool is_accelerator() const {
        return kind == DeviceKind::Accelerator || kind == DeviceKind::PeerAccelerator;
    }
};

/// 根据设备自身属性计算相对性能/带宽估算（与 runtime::DeviceCapability 的算法一致）。
inline void populate_device_scores(DeviceCapabilities& d) {
    if (d.kind == DeviceKind::HostCpu || d.kind == DeviceKind::HostRam) {
        d.compute_score = d.compute_units > 0 ? (double) d.compute_units : 1.0;
        d.bandwidth_score = 0.0;
        return;
    }
    const double cu = d.compute_units > 0 ? (double) d.compute_units : 1.0;
    const double warp = d.warp_size > 0 ? (double) d.warp_size : 1.0;
    const double clk = d.clock_rate_khz > 0 ? (double) d.clock_rate_khz / 1.0e6 : 1.0;
    d.compute_score = cu * warp * clk;
    d.bandwidth_score = d.memory_bus_width > 0 && d.clock_rate_khz > 0
                            ? (double) d.memory_bus_width * (double) d.clock_rate_khz * 2.0 / 8.0
                            : (double) d.total_bytes;
}

/// 多设备拓扑按能力排序：可用加速器优先，性能估算高者在前，容量大者其次；宿主 CPU 在后。
inline std::vector<DeviceCapabilities> order_devices_by_capability(std::vector<DeviceCapabilities> devices) {
    for (auto& d : devices) populate_device_scores(d);
    std::stable_sort(devices.begin(), devices.end(), [](const DeviceCapabilities& a, const DeviceCapabilities& b) {
        const bool acpu = a.kind == DeviceKind::HostCpu || a.kind == DeviceKind::HostRam;
        const bool bcpu = b.kind == DeviceKind::HostCpu || b.kind == DeviceKind::HostRam;
        if (acpu != bcpu) return !acpu;
        if (a.compute_score != b.compute_score) return a.compute_score > b.compute_score;
        if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
        return false;
    });
    return devices;
}


struct DevicePlanRequest {
    PlacementMode mode = PlacementMode::Auto;
    int n_layers = 0;
    int n_experts = 0;                            ///< 0 表示 dense 模型
    std::uint64_t dense_layer_bytes = 0;          ///< 每层 dense 权重字节数
    std::vector<std::uint64_t> expert_blob_bytes; ///< 单专家字节；空或 1 项表示所有层相同，否则按层
    std::uint64_t ple_bytes = 0;
    std::uint64_t kv_bytes = 0;
    std::uint64_t tensor_axis_extent = 0;         ///< TensorShard 的分片轴长度
    int tensor_shard_count = 0;                   ///< 0 = 所有支持 collective 的层设备
    PlePlacementPolicy ple_policy = PlePlacementPolicy::CapacityFirst;
    int preferred_ple_device = -1;                ///< 拓扑索引；仅当 capable 且容量允许时生效
    std::vector<std::pair<int, int>> ranked_experts; ///< (layer, expert)，热 -> 冷
    bool allow_cpu_fallback = true;
    bool allow_ssd_fallback = true;
};

struct DevicePlan {
    PlacementMode mode = PlacementMode::Single;
    std::vector<DeviceCapabilities> devices;      ///< 求解时使用的拓扑快照（顺序即优先级）
    std::vector<int> layer_owner;                 ///< [n_layers] 设备索引，-1 = 未放置
    std::vector<int> expert_owner;                ///< [n_layers * n_experts] 设备索引，-1 = RAM/SSD 回退
    int ple_owner = -1;
    int kv_owner = -1;
    std::vector<int> shard_devices;               ///< TensorShard 参与设备
    std::vector<std::pair<std::uint64_t, std::uint64_t>> shard_ranges;
    std::string shard_axis;
    std::uint64_t fallback_bytes = 0;             ///< 未放置、回退到 RAM/SSD 的字节数
    std::uint64_t unplaced_dense_bytes = 0;

    int owner_of(int layer, int expert, int n_experts) const {
        if (layer < 0 || expert < 0 || n_experts <= 0) return -1;
        if (layer >= (int) layer_owner.size()) return -1;
        const std::size_t idx = (std::size_t) layer * (std::size_t) n_experts + (std::size_t) expert;
        return idx < expert_owner.size() ? expert_owner[idx] : -1;
    }
    bool owns_layer(int device, int layer) const {
        return layer >= 0 && layer < (int) layer_owner.size() && layer_owner[(std::size_t) layer] == device;
    }
    bool owns_ple(int device) const { return ple_owner == device; }
    bool owns_kv(int device) const { return kv_owner == device; }

    std::string describe() const {
        std::ostringstream os;
        os << "mode=" << placement_mode_name(mode) << " devices={";
        for (std::size_t i = 0; i < devices.size(); ++i) {
            if (i) os << ", ";
            os << i << ":" << devices[i].name << "(" << device_kind_name(devices[i].kind) << ")"
               << " usable=" << devices[i].usable_bytes();
        }
        os << "} ple_owner=" << ple_owner << " kv_owner=" << kv_owner;
        if (!layer_owner.empty()) {
            os << " layers={";
            for (std::size_t l = 0; l < layer_owner.size(); ++l) {
                if (l) os << ",";
                os << layer_owner[l];
            }
            os << "}";
        }
        if (!shard_devices.empty()) {
            os << " shards=" << shard_axis << ":{";
            for (std::size_t i = 0; i < shard_devices.size(); ++i) {
                if (i) os << ", ";
                os << shard_devices[i] << ":" << shard_ranges[i].first << ".." << shard_ranges[i].second;
            }
            os << "}";
        }
        if (fallback_bytes) os << " fallback_bytes=" << fallback_bytes;
        return os.str();
    }
};

namespace detail {

inline bool add_overflows(std::uint64_t a, std::uint64_t b) {
    return a > UINT64_MAX - b;
}

inline std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) {
    return add_overflows(a, b) ? UINT64_MAX : a + b;
}

inline std::uint64_t expert_bytes_for(const DevicePlanRequest& req, int layer) {
    if (req.expert_blob_bytes.empty()) return 0;
    if (req.expert_blob_bytes.size() == 1) return req.expert_blob_bytes[0];
    if (layer < 0 || layer >= (int) req.expert_blob_bytes.size()) return 0;
    return req.expert_blob_bytes[(std::size_t) layer];
}

inline bool can_hold_experts(const DeviceCapabilities& d, bool allow_cpu, bool allow_ssd) {
    if (!d.compute) return false;
    if (d.kind == DeviceKind::HostRam) return allow_ssd;
    if (d.kind == DeviceKind::HostCpu) return allow_cpu;
    return d.holds_experts;
}

inline bool can_hold_layers(const DeviceCapabilities& d) {
    return d.compute && d.holds_layers && d.is_accelerator();
}

inline int pick_ple_device(const DevicePlanRequest& req, const DevicePlan& plan,
                           std::vector<std::uint64_t>& remaining) {
    if (req.ple_bytes == 0) return -1;
    auto fits = [&](int i, bool allow_host) -> bool {
        const DeviceCapabilities& d = plan.devices[(std::size_t) i];
        if (!d.holds_ple) return false;
        if (!allow_host && !d.is_accelerator()) return false;
        return remaining[(std::size_t) i] >= req.ple_bytes;
    };
    if (req.preferred_ple_device >= 0 && req.preferred_ple_device < (int) plan.devices.size() &&
        fits(req.preferred_ple_device, true))
        return req.preferred_ple_device;

    // 溢出保护：若专家已落到非加速器，则优先宿主 CPU 提供 PLE，避免占用加速器剩余空间。
    if (req.ple_policy == PlePlacementPolicy::HostOnExpertSpill) {
        bool spill = false;
        for (int owner : plan.expert_owner)
            if (owner >= 0 && !plan.devices[(std::size_t) owner].is_accelerator()) spill = true;
        if (spill) {
            for (int i = 0; i < (int) plan.devices.size(); ++i)
                if (plan.devices[(std::size_t) i].kind == DeviceKind::HostCpu && fits(i, true)) return i;
        }
    }
    for (int i = 0; i < (int) plan.devices.size(); ++i)
        if (fits(i, true)) return i;
    return -1;
}

inline bool place_experts(const DevicePlanRequest& req, DevicePlan& plan,
                          std::vector<std::uint64_t>& remaining) {
    const std::size_t n_layers = (std::size_t) std::max(0, req.n_layers);
    const std::size_t n_experts = (std::size_t) std::max(0, req.n_experts);
    if (n_layers == 0 || n_experts == 0) return true;
    plan.expert_owner.assign(n_layers * n_experts, -1);
    std::vector<std::uint8_t> seen(n_layers * n_experts, 0);
    auto place = [&](int l, int e) {
        if (l < 0 || e < 0 || l >= req.n_layers || e >= req.n_experts) return;
        const std::size_t idx = (std::size_t) l * n_experts + (std::size_t) e;
        if (seen[idx]) return;
        seen[idx] = 1;
        const std::uint64_t bytes = expert_bytes_for(req, l);
        for (int i = 0; i < (int) plan.devices.size(); ++i) {
            const DeviceCapabilities& d = plan.devices[(std::size_t) i];
            if (!can_hold_experts(d, req.allow_cpu_fallback, req.allow_ssd_fallback)) continue;
            if (d.kind == DeviceKind::HostRam && !req.allow_ssd_fallback) continue;
            if (remaining[(std::size_t) i] < bytes) continue;
            remaining[(std::size_t) i] -= bytes;
            plan.expert_owner[idx] = i;
            return;
        }
        plan.fallback_bytes = sat_add(plan.fallback_bytes, bytes);
    };
    for (const auto& pr : req.ranked_experts) place(pr.first, pr.second);
    for (int l = 0; l < req.n_layers; ++l)
        for (int e = 0; e < req.n_experts; ++e) place(l, e);
    return true;
}

}  // namespace detail

inline bool solve_device_plan(const DevicePlanRequest& req, const std::vector<DeviceCapabilities>& topology,
                              DevicePlan& out, std::string& err) {
    out = DevicePlan{};
    err.clear();
    if (req.n_layers < 0 || req.n_experts < 0) {
        err = "negative layer or expert count";
        return false;
    }
    if (topology.empty()) {
        err = "empty device topology";
        return false;
    }
    if (topology.size() > 126) {
        err = "more than 126 devices (owner indices are stored as signed bytes)";
        return false;
    }
    if (req.n_experts > 0 && req.n_layers > 0 && req.expert_blob_bytes.empty()) {
        err = "expert placement needs expert_blob_bytes";
        return false;
    }
    out.devices = topology;
    if (out.devices.size() > 126) out.devices.resize(126);
    const int ndev = (int) out.devices.size();
    std::vector<std::uint64_t> remaining((std::size_t) ndev);
    for (int i = 0; i < ndev; ++i) remaining[(std::size_t) i] = out.devices[(std::size_t) i].usable_bytes();

    auto count_layer_devices = [&]() {
        int n = 0;
        for (const auto& d : out.devices) if (detail::can_hold_layers(d)) ++n;
        return n;
    };
    auto total_dense = [&]() {
        if (req.dense_layer_bytes == 0 || req.n_layers == 0) return std::uint64_t(0);
        if (req.dense_layer_bytes > UINT64_MAX / (std::uint64_t) req.n_layers) return UINT64_MAX;
        return req.dense_layer_bytes * (std::uint64_t) req.n_layers + req.kv_bytes;
    };
    auto first_layer_device_fits = [&]() {
        for (const auto& d : out.devices) {
            if (!detail::can_hold_layers(d)) continue;
            return d.usable_bytes() >= total_dense();
        }
        return false;
    };

    PlacementMode mode = req.mode;
    if (mode == PlacementMode::Auto) {
        const bool has_dense = req.n_layers > 0 && req.dense_layer_bytes > 0;
        const bool has_experts = req.n_experts > 0 && req.n_layers > 0;
        if (req.tensor_shard_count > 0 && ndev >= req.tensor_shard_count) {
            mode = PlacementMode::TensorShard;
        } else if (has_dense && has_experts && !first_layer_device_fits() && count_layer_devices() >= 2) {
            mode = PlacementMode::Hybrid;
        } else if (has_experts) {
            mode = PlacementMode::ExpertHotCold;
        } else if (has_dense && !first_layer_device_fits() && count_layer_devices() >= 2) {
            mode = PlacementMode::LayerSplit;
        } else {
            mode = PlacementMode::Single;
        }
    }
    out.mode = mode;
    const std::size_t n_layers = (std::size_t) std::max(0, req.n_layers);
    const std::size_t n_experts = (std::size_t) std::max(0, req.n_experts);
    out.layer_owner.assign(n_layers, -1);
    out.expert_owner.assign(n_layers * n_experts, -1);

    // KV 预留：分层/混合模式按层分摊到各层 owner；其余模式挂在首个可承载 KV 的设备。
    auto place_kv_total = [&]() -> bool {
        if (req.kv_bytes == 0) return true;
        for (int i = 0; i < ndev; ++i) {
            const auto& d = out.devices[(std::size_t) i];
            if (!d.compute || !d.holds_kv || !d.is_accelerator()) continue;
            if (remaining[(std::size_t) i] < req.kv_bytes) continue;
            remaining[(std::size_t) i] -= req.kv_bytes;
            out.kv_owner = i;
            return true;
        }
        out.kv_owner = -1;
        return false;
    };
    auto place_kv_for_layer = [&](int owner) {
        if (req.kv_bytes == 0 || owner < 0 || n_layers == 0) return;
        const std::uint64_t per = (req.kv_bytes + (std::uint64_t) n_layers - 1) / (std::uint64_t) n_layers;
        if (remaining[(std::size_t) owner] < per) return;
        remaining[(std::size_t) owner] -= per;
        if (out.kv_owner < 0) out.kv_owner = owner;
    };

    auto place_layers_first_fit = [&](bool per_layer_kv) -> bool {
        if (req.n_layers == 0 || req.dense_layer_bytes == 0) return true;
        for (int l = 0; l < req.n_layers; ++l) {
            int picked = -1;
            for (int i = 0; i < ndev; ++i) {
                if (!detail::can_hold_layers(out.devices[(std::size_t) i])) continue;
                if (remaining[(std::size_t) i] < req.dense_layer_bytes) continue;
                picked = i;
                break;
            }
            if (picked < 0) {
                out.unplaced_dense_bytes = detail::sat_add(out.unplaced_dense_bytes, req.dense_layer_bytes);
                continue;
            }
            remaining[(std::size_t) picked] -= req.dense_layer_bytes;
            out.layer_owner[(std::size_t) l] = picked;
            if (per_layer_kv) place_kv_for_layer(picked);
        }
        return out.unplaced_dense_bytes == 0;
    };

    auto place_ple_now = [&]() {
        if (req.ple_bytes == 0 || out.ple_owner >= 0) return;
        const int d = detail::pick_ple_device(req, out, remaining);
        if (d >= 0) {
            remaining[(std::size_t) d] -= req.ple_bytes;
            out.ple_owner = d;
        }
    };

    if (mode == PlacementMode::Single) {
        int pick = -1;
        const std::uint64_t need = total_dense();
        for (int i = 0; i < ndev; ++i) {
            if (!detail::can_hold_layers(out.devices[(std::size_t) i])) continue;
            // Single 模式先选能容纳层/KV 的首个加速器；专家和 PLE 仍由统一求解器按能力放置。
            if (out.devices[(std::size_t) i].usable_bytes() >= need) { pick = i; break; }
        }
        if (pick < 0) {
            for (int i = 0; i < ndev; ++i)
                if (detail::can_hold_layers(out.devices[(std::size_t) i])) { pick = i; break; }
        }
        if (pick < 0) {
            err = "single-device placement: no accelerator can hold model layers";
            return false;
        }
        if (req.kv_bytes > remaining[(std::size_t) pick]) {
            err = "single-device placement: device cannot hold KV reserve";
            return false;
        }
        remaining[(std::size_t) pick] -= req.kv_bytes;
        out.kv_owner = pick;
        if (!place_layers_first_fit(false)) {
            err = "single-device placement: dense layers do not fit on any accelerator";
            return false;
        }
        // 单设备优先：先在 pick 上放 PLE/专家，再考虑其它设备。
        if (req.ple_bytes > 0) {
            if (out.devices[(std::size_t) pick].holds_ple && remaining[(std::size_t) pick] >= req.ple_bytes) {
                remaining[(std::size_t) pick] -= req.ple_bytes;
                out.ple_owner = pick;
            } else {
                place_ple_now();
            }
        }
        // 单设备模式仍允许其他设备承接放不下的专家/宿主 PLE（能力声明决定）。
        if (req.n_experts > 0 && req.n_layers > 0) {
            std::vector<std::uint64_t> single_rem = remaining;
            for (int l = 0; l < req.n_layers; ++l) {
                for (int e = 0; e < req.n_experts; ++e) {
                    const std::size_t idx = (std::size_t) l * n_experts + (std::size_t) e;
                    const std::uint64_t bytes = detail::expert_bytes_for(req, l);
                    if (remaining[(std::size_t) pick] < bytes) continue;
                    // 仅当该设备能承载专家时才放，否则留给通用热冷逻辑的下方路径
                    if (!detail::can_hold_experts(out.devices[(std::size_t) pick], req.allow_cpu_fallback,
                                                  req.allow_ssd_fallback)) continue;
                    remaining[(std::size_t) pick] -= bytes;
                    out.expert_owner[idx] = pick;
                }
            }
            std::vector<std::uint8_t> placed(n_layers * n_experts, 0);
            for (std::size_t i = 0; i < out.expert_owner.size(); ++i) placed[i] = out.expert_owner[i] >= 0 ? 1 : 0;
            for (std::size_t i = 0; i < out.expert_owner.size(); ++i) {
                if (placed[i]) continue;
                const int l = (int) (i / n_experts);
                const std::uint64_t bytes = detail::expert_bytes_for(req, l);
                bool done = false;
                for (int d = 0; d < ndev && !done; ++d) {
                    if (!detail::can_hold_experts(out.devices[(std::size_t) d], req.allow_cpu_fallback,
                                                  req.allow_ssd_fallback)) continue;
                    if (remaining[(std::size_t) d] < bytes) continue;
                    remaining[(std::size_t) d] -= bytes;
                    out.expert_owner[i] = d;
                    done = true;
                }
                if (!done) out.fallback_bytes = detail::sat_add(out.fallback_bytes, bytes);
            }
        }
        return true;
    }

    if (mode == PlacementMode::TensorShard) {
        std::vector<int> cand;
        for (int i = 0; i < ndev; ++i) {
            const auto& d = out.devices[(std::size_t) i];
            if (detail::can_hold_layers(d) && d.supports_collective) cand.push_back(i);
        }
        if (req.tensor_shard_count > 0 && (int) cand.size() > req.tensor_shard_count) cand.resize((std::size_t) req.tensor_shard_count);
        if (cand.size() < 2) {
            err = "tensor shard placement needs at least two accelerators with collective support";
            return false;
        }
        const std::uint64_t shards = (std::uint64_t) cand.size();
        std::uint64_t total = detail::sat_add(total_dense(),
            detail::sat_add(req.n_experts > 0 && req.n_layers > 0
                ? detail::expert_bytes_for(req, 0) * (std::uint64_t) req.n_experts * (std::uint64_t) req.n_layers : 0,
                req.ple_bytes));
        const std::uint64_t per_shard = (total + shards - 1) / shards;
        for (int i : cand) {
            if (out.devices[(std::size_t) i].usable_bytes() < per_shard) {
                err = "tensor shard placement: shard does not fit on device " + std::to_string(i);
                return false;
            }
            remaining[(std::size_t) i] -= per_shard;
        }
        out.shard_devices = cand;
        out.shard_axis = "hidden";
        const std::uint64_t extent = req.tensor_axis_extent;
        for (std::size_t s = 0; s < cand.size(); ++s) {
            const std::uint64_t b = extent ? (extent * (std::uint64_t) s) / shards : (std::uint64_t) s;
            const std::uint64_t e = extent ? (extent * ((std::uint64_t) s + 1)) / shards : (std::uint64_t) s + 1;
            out.shard_ranges.emplace_back(b, e);
        }
        // 分层/专家/上下文资源在张量分片下按首设备记录（权重本身已是分片）。
        for (int l = 0; l < req.n_layers; ++l) out.layer_owner[(std::size_t) l] = cand[0];
        if (req.n_experts > 0 && req.n_layers > 0)
            for (int l = 0; l < req.n_layers; ++l)
                for (int e = 0; e < req.n_experts; ++e)
                    out.expert_owner[(std::size_t) l * n_experts + (std::size_t) e] = cand[0];
        out.kv_owner = req.kv_bytes > 0 ? cand[0] : -1;
        place_ple_now();
        return true;
    }

    // LayerSplit / ExpertHotCold / Hybrid
    if (mode == PlacementMode::LayerSplit || mode == PlacementMode::Hybrid) {
        const bool per_layer_kv = true;
        if (!place_layers_first_fit(per_layer_kv)) {
            err = "layer split placement: dense layers do not fit in accelerators";
            return false;
        }
        if (req.ple_policy == PlePlacementPolicy::LatencyFirst) place_ple_now();
    } else {
        // ExpertHotCold: dense 层与 KV 在加速器上按优先级放置（不按层切到 CPU）。
        if (req.n_layers > 0 && req.dense_layer_bytes > 0) {
            for (int l = 0; l < req.n_layers; ++l) {
                int picked = -1;
                for (int i = 0; i < ndev; ++i) {
                    if (!detail::can_hold_layers(out.devices[(std::size_t) i])) continue;
                    if (remaining[(std::size_t) i] < req.dense_layer_bytes) continue;
                    picked = i;
                    break;
                }
                if (picked < 0) {
                    out.unplaced_dense_bytes = detail::sat_add(out.unplaced_dense_bytes, req.dense_layer_bytes);
                    continue;
                }
                remaining[(std::size_t) picked] -= req.dense_layer_bytes;
                out.layer_owner[(std::size_t) l] = picked;
                if (l == 0) {
                    if (req.kv_bytes > remaining[(std::size_t) picked]) {
                        err = "expert hot-cold placement: hot device cannot hold KV reserve";
                        return false;
                    }
                    remaining[(std::size_t) picked] -= req.kv_bytes;
                    out.kv_owner = picked;
                }
            }
            if (out.unplaced_dense_bytes) {
                err = "expert hot-cold placement: dense layers do not fit in accelerators";
                return false;
            }
        }
        if (req.ple_policy == PlePlacementPolicy::LatencyFirst) place_ple_now();
    }

    // 专家放置：按热->冷 ranked，再按 (layer, expert) 顺序 first-fit 设备优先级表。
    if (req.n_experts > 0 && req.n_layers > 0) {
        // 先把专家放到层 owner（若该设备可承载且有容量），否则按优先级表热冷放置。
        if (mode == PlacementMode::LayerSplit || mode == PlacementMode::Hybrid) {
            std::vector<std::uint8_t> seen(n_layers * n_experts, 0);
            auto place_one = [&](int l, int e) {
                if (l < 0 || e < 0 || l >= req.n_layers || e >= req.n_experts) return;
                const std::size_t idx = (std::size_t) l * n_experts + (std::size_t) e;
                if (seen[idx]) return;
                seen[idx] = 1;
                const std::uint64_t bytes = detail::expert_bytes_for(req, l);
                int owner = out.layer_owner[(std::size_t) l];
                if (owner >= 0) {
                    const auto& d = out.devices[(std::size_t) owner];
                    if (detail::can_hold_experts(d, req.allow_cpu_fallback, req.allow_ssd_fallback) &&
                        remaining[(std::size_t) owner] >= bytes) {
                        remaining[(std::size_t) owner] -= bytes;
                        out.expert_owner[idx] = owner;
                        return;
                    }
                }
                for (int i = 0; i < ndev; ++i) {
                    if (!detail::can_hold_experts(out.devices[(std::size_t) i], req.allow_cpu_fallback,
                                                  req.allow_ssd_fallback)) continue;
                    if (remaining[(std::size_t) i] < bytes) continue;
                    remaining[(std::size_t) i] -= bytes;
                    out.expert_owner[idx] = i;
                    return;
                }
                out.fallback_bytes = detail::sat_add(out.fallback_bytes, bytes);
            };
            for (const auto& pr : req.ranked_experts) place_one(pr.first, pr.second);
            for (int l = 0; l < req.n_layers; ++l)
                for (int e = 0; e < req.n_experts; ++e) place_one(l, e);
        } else {
            detail::place_experts(req, out, remaining);
        }
    }

    // PLE 通用放置：按能力与剩余容量选择，不做设备类型特判（策略见上）。
    if (req.ple_policy != PlePlacementPolicy::LatencyFirst) place_ple_now();

    return true;
}

}  // namespace strata::platform
