// include/strata/core/graph.hpp - 图捕获与重放（用于按 (layer_type, n_tokens) 缓存固定层序列）。
#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>

#include "strata/platform/runtime.hpp"

namespace strata::core {

/// 注意力层类型：GDN 与 QSA。
enum class LayerType : int { GDN = 0, QSA = 1 };
inline const char* to_string(LayerType t) { return t == LayerType::GDN ? "GDN" : "QSA"; }

/// 一张已捕获的图：拥有 GraphExec 与完成事件，仅可移动。
///
/// 注意：图的输入缓冲区在重放时重新读取数据，但节点内的内核参数在捕获时即被固化，
/// 因此每步变化的标量（位置、token id 等）必须放在设备缓冲区中，而不是作为内核参数。
class CapturedGraph {
public:
    CapturedGraph() = default;
    ~CapturedGraph() { reset(); }
    CapturedGraph(const CapturedGraph&) = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
    CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
    CapturedGraph& operator=(CapturedGraph&& o) noexcept;

    bool begin(rt::Stream stream, std::string& err);
    bool end(rt::Stream stream, std::string& err);
    bool launch(rt::Stream stream, std::string& err) const;
    bool wait_ms(int timeout_ms) const;
    bool valid() const { return exec_ != nullptr; }

private:
    void reset();
    rt::Graph graph_ = nullptr;
    rt::GraphExec exec_ = nullptr;
    rt::Event done_ = nullptr;
};

/// 捕获一次、多次重放，按 (layer_type, n_tokens) 索引。
class GraphRegistry {
public:
    explicit GraphRegistry(rt::Stream stream) : stream_(stream) {}

    bool record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err);
    const CapturedGraph* find(LayerType type, int n_tokens) const;
    bool launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const;

    size_t size() const { return graphs_.size(); }
    size_t captures() const { return captures_; }

private:
    using Key = std::pair<int, int>;
    rt::Stream stream_ = nullptr;
    std::map<Key, CapturedGraph> graphs_;
    size_t captures_ = 0;
};

}  // namespace strata::core
