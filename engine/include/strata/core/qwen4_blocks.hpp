// include/strata/core/qwen4_blocks.hpp - Qwen4 大计算块（非单内核）的位级测试与性能基线入口。
#pragma once

namespace strata::core {

/// `strata --qwen4-block-test` / `--qwen4-block-bench` / `--qwen4-block-list` 的入口。
/// 返回进程退出码：0 成功，1 失败。
int qwen4_block_main(int argc, char** argv);

}  // namespace strata::core
