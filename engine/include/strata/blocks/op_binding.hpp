// include/strata/blocks/op_binding.hpp - 图算子到计算块的静态绑定。
//
// graph::OpKind 是后端无关的算子种类；执行器通过这里查询它所属的平级计算块与执行位置，
// 不再在各处写 op 到层内代码的隐含映射。
#pragma once

#include "strata/blocks/block.hpp"
#include "strata/graph/graph.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

/// 算子由哪一侧执行：pre 阶段设备图内、外部池（如 CPU/VRAM routed experts）、post 收尾。
enum class OpPlacement : std::uint8_t {
    Pre = 0,
    External,
    Post,
};

struct OpBinding {
    BlockKind block = BlockKind::Count;
    OpPlacement placement = OpPlacement::Pre;
};

/// 返回 `op` 的绑定；未知算子返回 `block == BlockKind::Count` 的无效绑定。
const OpBinding& op_binding(graph::OpKind op) noexcept;
bool has_op_binding(graph::OpKind op) noexcept;
const char* op_placement_name(OpPlacement placement) noexcept;

/// 检查编译图中每个算子都有合法的计算块绑定。
bool validate_op_bindings(const graph::CompiledGraph& graph, std::string* err = nullptr);

}  // namespace strata::blocks
