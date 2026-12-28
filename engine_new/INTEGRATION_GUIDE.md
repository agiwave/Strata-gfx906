# 新架构集成指南

## 当前状态

新架构已搭建完成基础框架，正在进行 Phase 3（前向传播集成）。

### 已完成
- ✓ 核心接口定义（Model, Engine, Session）
- ✓ ACE 运行时集成
- ✓ StrataFileReader 集成
- ✓ WeightTable 集成
- ✓ SessionState 集成

### 进行中
- 🚧 前向传播实现（需要完成权重加载和会话初始化）

## 集成步骤

### 1. 完成权重加载

当前 `Qwen4Model::load()` 中需要完成：

```cpp
// 参考 engine/src/modules/qwen4/generate.cpp 中的权重加载
// 关键步骤：
// 1. 使用 WeightTable::load() 加载权重
// 2. 调用 session_init_meta() 初始化会话
// 3. 准备 KV cache 和其他状态
```

### 2. 实现前向传播

当前 `Qwen4Model::forward()` 中需要完成：

```cpp
// 参考 engine/src/modules/qwen4/session.cpp 中的 session_token()
// 关键步骤：
// 1. 准备输入数据（embeddings）
// 2. 调用 session_token() 或 session_loop()
// 3. 获取输出 logits
// 4. 采样 token
```

### 3. 集成测试

创建端到端测试：
```cpp
// engine_new/tests/test_inference.cpp
// 1. 加载模型
// 2. 运行推理
// 3. 对比旧实现结果
```

## 关键依赖

### 现有代码位置
- `engine/src/modules/qwen4/session.cpp` - session_token(), session_loop()
- `engine/src/modules/qwen4/generate.cpp` - 权重加载逻辑
- `engine/src/engine/artifact/strata_reader.cpp` - 文件读取
- `engine/include/strata/core/weight_table.hpp` - 权重表

### 需要集成的函数
- `strata::core::session_token()` - 单 token 前向传播
- `strata::core::session_loop()` - 批量处理
- `strata::core::session_init_meta()` - 会话初始化
- `strata::core::WeightTable::load()` - 权重加载

## 集成策略

### 策略 1: 直接调用（推荐）
直接在新架构中调用现有的 session 函数，这些函数已经实现了完整的计算逻辑。

**优点**: 
- 快速集成
- 复用经过验证的代码
- 保持计算一致性

**缺点**: 
- 需要适配接口

### 策略 2: 重新实现
基于现有代码重新实现前向传播逻辑。

**优点**: 
- 完全控制
- 可以优化

**缺点**: 
- 工作量大
- 容易引入错误

### 策略 3: 包装器
创建包装器适配现有函数到新接口。

**优点**: 
- 灵活
- 可以逐步迁移

**缺点**: 
- 增加抽象层

## 推荐方案

**采用策略 1（直接调用）**，原因：
1. 现有代码已经过充分验证
2. 快速实现功能
3. 便于对比测试
4. 降低引入错误的风险

## 下一步行动

1. **完成权重加载**
   - 集成 WeightTable::load()
   - 实现 session_init_meta() 调用
   - 准备必要的状态

2. **实现前向传播**
   - 取消 session_token() 调用的注释
   - 准备输入数据
   - 处理输出

3. **创建测试**
   - 端到端推理测试
   - 与旧实现对比
   - 性能测试

4. **集成到构建系统**
   - 添加新的 CMake 目标
   - 更新构建配置
   - 确保测试通过

## 时间估算

- 权重加载集成: 1-2 天
- 前向传播实现: 1 天
- 测试验证: 1 天
- 构建集成: 0.5 天

**总计**: 3-4 天

## 参考资料

- `engine_new/ARCHITECTURE.md` - 架构设计
- `engine_new/PROGRESS.md` - 开发进度
- `engine/src/modules/qwen4/session.cpp` - 参考实现

