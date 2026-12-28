# Strata Engine - 新架构

## 设计理念
参考 HuggingFace Transformers、llama.cpp、vLLM 等现代 LLM 推理库，
设计一套干净的引擎/模型分离架构。

## 核心原则
1. **引擎/模型分离**: 引擎负责调度，模型负责计算
2. **清晰接口**: Model、Engine、Session 三层抽象
3. **可扩展**: 支持多模型（Qwen4、Llama、等）
4. **简洁**: 避免旧架构的复杂度

## 目录结构
```
engine_new/
├── include/strata/
│   ├── engine/          # 引擎接口
│   └── models/          # 模型接口
├── src/
│   ├── engine/          # 引擎实现
│   └── models/          # 模型实现
└── tests/               # 测试
```

## 开发计划
- [ ] Phase 1: 核心接口定义
- [ ] Phase 2: 基础引擎实现
- [ ] Phase 3: Qwen4 模型集成
- [ ] Phase 4: 请求循环
- [ ] Phase 5: 测试验证
- [ ] Phase 6: 迁移旧功能

