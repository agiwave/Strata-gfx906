# Strata Engine 新架构

## 设计目标
参考 HuggingFace Transformers、llama.cpp、vLLM 等现代 LLM 库，
构建一套干净的引擎/模型分离架构。

## 核心原则

### 1. 引擎/模型分离
- **引擎层**: 通用的推理循环、会话管理、批处理
- **模型层**: 模型特定的计算逻辑（通过 Model 接口）

### 2. 清晰的接口
```cpp
Model     - 模型抽象（load, forward, config）
Engine    - 引擎核心（initialize, create_session, run_loop）
Session   - 会话管理（generate, stop）
```

### 3. 渐进式集成
- 先搭建框架，再逐步集成现有代码
- 保持与旧实现并行，对比验证
- 功能完整后再删除旧代码

## 架构分层

```
┌─────────────────────────────────────┐
│  Application Layer                  │
│  (CLI, Server, Test)                │
├─────────────────────────────────────┤
│  Engine Layer                       │
│  - Request scheduling               │
│  - Session management               │
│  - Batch processing                 │
├─────────────────────────────────────┤
│  Model Interface                    │
│  - forward()                        │
│  - load()                           │
│  - config()                         │
├─────────────────────────────────────┤
│  Model Implementation               │
│  (Qwen4, Llama, etc.)               │
│  - ACE kernels                      │
│  - Weight management                │
└─────────────────────────────────────┘
```

## 目录结构

```
engine_new/
├── include/strata/
│   ├── engine/          # 引擎接口
│   │   ├── engine.hpp
│   │   ├── model.hpp
│   │   ├── session.hpp
│   │   └── config.hpp
│   └── models/          # 模型接口
│       └── qwen4.hpp
├── src/
│   ├── engine/          # 引擎实现
│   │   ├── engine.cpp
│   │   ├── session.cpp
│   │   ├── ace_runtime.cpp
│   │   └── weight_loader.cpp
│   └── models/          # 模型实现
│       ├── qwen4.cpp
│       ├── qwen4_forward.cpp
│       └── qwen4_kernels.cpp
└── tests/               # 测试
    ├── test_engine.cpp
    └── test_qwen4_load.cpp
```

## 集成计划

### Phase 1: 基础框架 ✓
- [x] 定义核心接口
- [x] 实现基础类
- [x] 创建测试程序

### Phase 2: ACE 集成 ✓
- [x] 集成 StrataFileReader
- [x] 集成 WeightTable
- [x] 集成 SessionState

### Phase 3: 前向传播 🚧
- [ ] 实现真实的 forward() 调用
- [ ] 集成 session_token() / session_loop()
- [ ] 实现 token 采样

### Phase 4: 测试验证
- [ ] 单元测试
- [ ] 与旧实现对比
- [ ] 性能测试

### Phase 5: 迁移
- [ ] 替换旧代码
- [ ] 更新构建系统
- [ ] 删除 engine_new/

## 关键决策

### 为什么从零开始？
1. **旧代码耦合严重**: generate.cpp 27k 行，难以提取
2. **架构不清晰**: 引擎和模型逻辑混杂
3. **渐进式提取太慢**: 每次只能提取几十行
4. **新架构更清晰**: 参考业界最佳实践

### 为什么保留旧代码？
1. **功能完整性**: 旧代码已经验证可用
2. **对比验证**: 新实现需要与旧实现对比
3. **渐进迁移**: 确保功能不退化

### 如何集成现有代码？
1. **直接使用**: 复用现有的 ACE 内核和工具类
2. **适配接口**: 将现有函数适配到新接口
3. **逐步替换**: 先并行运行，再逐步替换

## 当前状态

- **代码量**: ~900 行
- **文件数**: 13 个源文件
- **完成度**: Phase 2 完成，Phase 3 进行中
- **下一步**: 实现真实的 forward() 调用

## 参考资料

- HuggingFace Transformers: https://github.com/huggingface/transformers
- llama.cpp: https://github.com/ggerganov/llama.cpp
- vLLM: https://github.com/vllm-project/vllm
- TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM

