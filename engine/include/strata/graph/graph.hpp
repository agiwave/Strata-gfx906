// include/strata/graph/graph.hpp - 轻量计算图 IR。
//
// 图只描述“有哪些算子、按什么顺序执行、读写哪些张量槽”，不绑定任何设备或内核：
//   * TensorSlot：张量槽（ID + 诊断名），由 GraphBuilder 显式声明为输入或算子产出；
//   * OpNode：算子种类 + 读写槽列表；无隐式全局状态；
//   * CompiledGraph：有序算子列表 + 输入槽，validate 负责检查未定义读与重复写；
//   * build_block_graph / build_model_graph：由 ModelSpec/ModelTopology 生成规范块图与整模型图。
//
// 执行器后续只需要根据图选择 kernel 绑定与轮次策略，不再在宿主代码里各写一套层顺序。
#pragma once

#include "strata/model/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::graph {

enum class OpKind : std::uint8_t {
    PleUpdate = 0,
    GrRead,
    GdnMixer,
    QsaMixer,
    GrWrite,
    Router,
    SharedExpert,
    MoeFfn,
    MoeCombine,
    Ffn,
    Count,
};

const char* op_kind_name(OpKind kind) noexcept;

struct TensorSlot {
    std::uint32_t id = 0;
    std::string name;
};

struct OpNode {
    OpKind kind = OpKind::GrRead;
    std::string name;
    std::vector<TensorSlot> reads;
    std::vector<TensorSlot> writes;
};

struct CompiledGraph {
    std::vector<TensorSlot> inputs;
    std::vector<OpNode> ops;
    bool empty() const noexcept { return ops.empty(); }
};

/// Topological validation: every read must be an input or produced by an earlier op; each slot has at most one
/// writer; an op may read and write the same slot (read-modify-write state such as the GDN recurrence).
bool validate(const CompiledGraph& graph, std::string* err = nullptr);

class GraphBuilder {
public:
    TensorSlot input(const std::string& name);
    TensorSlot value(const std::string& name);
    void add_op(OpKind kind, const std::string& name, std::vector<TensorSlot> reads,
                std::vector<TensorSlot> writes);
    CompiledGraph build(std::string* err = nullptr) const;

private:
    std::vector<TensorSlot> inputs_;
    std::vector<OpNode> ops_;
    std::uint32_t next_id_ = 1;
};

/// Canonical graph for one model layer.  `shared_early` selects the shared-expert placement before the routed
/// experts (matching the layer-major walk); without it the shared branch folds into the combine.
CompiledGraph build_block_graph(const model::LayerSlot& slot, const model::ModelSpec& spec,
                                bool shared_early = true);

/// Canonical whole-model graph: every layer's block chained through the residual slots.
CompiledGraph build_model_graph(const model::ModelSpec& spec, bool shared_early = true);

}  // namespace strata::graph
