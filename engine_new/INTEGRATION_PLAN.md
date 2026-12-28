# 新架构集成计划

## 目标
将现有 ACE 内核集成到新架构中，实现完整的 Qwen4 推理。

## Phase 1: 集成 ACE 运行时 ✓
- [x] 创建基础框架
- [x] 定义 Model 接口
- [x] 实现 Engine 和 Session

## Phase 2: 集成现有代码
- [ ] 提取 Qwen4 特定的 ACE 内核调用
- [ ] 集成 WeightTable 加载
- [ ] 集成 SessionState 管理
- [ ] 集成 ModelGeometry 配置

## Phase 3: 实现前向传播
- [ ] Attention 层（GDN）
- [ ] FFN/MoE 层
- [ ] Layer normalization
- [ ] Token 采样

## Phase 4: 测试验证
- [ ] 单元测试
- [ ] 与旧实现对比测试
- [ ] 性能测试

## 关键集成点

### 1. ACE 运行时
```cpp
// 现有代码位置
engine/src/engine/runtime/llm/
engine/src/engine/ace_backend/

// 需要集成
- strata::rt API
- ACE 设备管理
- 内存管理
```

### 2. 权重加载
```cpp
// 现有代码位置
engine/src/engine/artifact/

// 需要集成
- GGUF 文件读取
- 权重量化/反量化
- 设备内存分配
```

### 3. 计算内核
```cpp
// 现有代码位置
engine/src/modules/qwen4/kernels/

// 需要集成
- ACE 内核描述符
- 内核调用封装
```

## 实施策略

1. **渐进式集成**: 先集成核心功能，再逐步添加
2. **保持兼容**: 新旧实现可以并行运行
3. **对比验证**: 确保新实现与旧实现结果一致
4. **性能优化**: 在功能正确后优化性能

## 时间估算

- Phase 2: 2-3 天
- Phase 3: 3-4 天
- Phase 4: 1-2 天

总计: 1 周左右

