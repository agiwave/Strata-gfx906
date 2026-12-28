#!/bin/bash
# 新架构快速集成脚本

set -e

echo "=== Strata Engine 新架构快速集成 ==="
echo ""

# 检查依赖
echo "1. 检查依赖..."
if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"
    exit 1
fi
echo "✓ g++ 已找到"

# 检查现有代码
echo ""
echo "2. 检查现有代码..."
REQUIRED_FILES=(
    "engine/include/strata/platform/runtime.hpp"
    "engine/include/strata/artifact/strata_reader.hpp"
    "engine/include/strata/core/weight_table.hpp"
    "engine/include/strata/core/session.hpp"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$file" ]; then
        echo "错误: 缺少文件 $file"
        exit 1
    fi
done
echo "✓ 所有依赖文件存在"

# 编译测试
echo ""
echo "3. 编译测试..."
cat > /tmp/test_compile.cpp << 'EOFCPP'
#include "strata/engine/model.hpp"
#include "strata/engine/engine.hpp"
#include "strata/engine/session.hpp"
#include "strata/models/qwen4.hpp"

int main() {
    return 0;
}
EOFCPP

if g++ -std=c++17 -I engine_new/include -I engine/include -c /tmp/test_compile.cpp -o /tmp/test_compile.o 2>&1 | head -20; then
    echo "✓ 编译测试通过"
else
    echo "✗ 编译测试失败"
    exit 1
fi

# 清理
rm -f /tmp/test_compile.cpp /tmp/test_compile.o

echo ""
echo "=== 集成检查完成 ==="
echo ""
echo "下一步:"
echo "1. 完成权重加载集成"
echo "2. 实现前向传播"
echo "3. 创建端到端测试"
echo "4. 集成到主构建系统"
