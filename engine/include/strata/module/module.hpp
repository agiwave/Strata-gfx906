// include/strata/module/module.hpp - 全项目唯一的计算模块公共头。
//
// 计算模块只暴露一个统一入口函数；模块实现、私有头与内核均不进入公共 include。
// 非计算基础设施（runtime/memory/policy/artifact/ace_backend/serve 等）通过 HostServices 注入，
// 不属于模块体系，不注册 module id，不参与 module::get 发现。
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::module {

using Instance = struct ModuleInstance*;   // 不透明模块实例句柄
using ModuleId = const char*;               // 计算模块唯一 id（snake_case，与目录名一致）
using OpId = std::uint16_t;                 // 模块内稳定的操作编号（schema 中声明）

enum class Category : std::uint8_t {
    Model,    // 完整模型计算架构（如 qwen4；层编排属于模型模块内部实现）
    Block,    // 计算块架构（如 gated_deltanet / sparse_attention / mixture_of_experts 等）
    Kernel,   // 计算内核架构（如 gemm / quantization / elementwise；也可作为块内部私有实现）
    Compute,  // 模型计算功能子模块（如 sampler / speculative_decoding）
};

enum class Cardinality : std::uint8_t { One, Optional, Many, OneOf };

enum Parallelism : std::uint32_t {
    kParallelNone = 0,
    kParallelData = 1u << 0,
    kParallelTensor = 1u << 1,
    kParallelPipeline = 1u << 2,
    kParallelExpert = 1u << 3,
    kParallelSequence = 1u << 4,
    kParallelShardableState = 1u << 5,
};

enum OpFlags : std::uint32_t {
    kOpNone = 0,
    kOpCapturable = 1u << 0,
    kOpStateful = 1u << 1,
    kOpExternal = 1u << 2,
    kOpAsync = 1u << 3,
    kOpCollective = 1u << 4,
    kOpMultiStage = 1u << 5,
    kOpDeviceLocal = 1u << 6,
};

// 模块计算状态（结果码）；跨模块接口不抛异常。
enum Status : std::uint32_t {
    kOk = 0,
    kInvalidArgument = 1,
    kNotSupported = 2,
    kRuntimeError = 3,
    kNotFound = 4,
};

struct PortDesc {
    const char* name;
    const char* role;
    std::uint32_t flags;
};

struct OpDesc {
    OpId id;
    const char* name;
    const PortDesc* inputs;
    std::uint16_t input_count;
    const PortDesc* outputs;
    std::uint16_t output_count;
    const char* const* stages;
    std::uint16_t stage_count;
    std::uint32_t flags;
};

struct ChildSlotDesc {
    const char* name;
    const char* const* variants;
    std::uint16_t variant_count;
    Cardinality cardinality;
    const OpId* required_ops;
    std::uint16_t required_op_count;
    std::uint32_t flags;
};

struct StateDesc {
    const char* name;
    std::uint32_t kind;
    std::uint32_t flags;
};

struct PolicyFieldDesc {
    const char* key;
    const char* env_alias;
    std::uint32_t type;
    const char* default_value;
};

struct ModuleSchema {
    const char* id;
    Category category;
    std::uint32_t version;
    const OpDesc* ops;
    std::uint16_t op_count;
    const ChildSlotDesc* children;
    std::uint16_t child_count;
    const StateDesc* states;
    std::uint16_t state_count;
    const PolicyFieldDesc* policies;
    std::uint16_t policy_count;
    std::uint32_t parallelism;   // 支持的并行/切分能力（Parallelism 位掩码）
};

// 多设备放置/分片描述：由框架/模型模块生成并注入，模块不维护全局当前设备/rank。
struct DevicePlacement {
    const void* devices = nullptr;   // runtime 不透明设备 handle 表
    std::uint16_t device_count = 0;
    std::uint16_t device_index = 0;
    std::uint16_t shard_rank = 0;
    std::uint16_t shard_count = 0;
    void* comm_group = nullptr;      // runtime/通信子系统提供的通信域 handle
};

struct ShardSpec {
    const char* axis = nullptr;      // 如 "hidden" / "expert" / "kv_head" / "layer"
    std::uint64_t range_begin = 0;
    std::uint64_t range_end = 0;
};

// 纯宿主放置规划辅助：由设备拓扑/分片计划构造交给模块 create 的 placement/shard。
inline DevicePlacement make_placement(const void* devices, std::uint16_t device_count,
                                      std::uint16_t device_index, std::uint16_t shard_rank,
                                      std::uint16_t shard_count, void* comm_group = nullptr) noexcept {
    DevicePlacement p;
    p.devices = devices;
    p.device_count = device_count;
    p.device_index = device_index;
    p.shard_rank = shard_rank;
    p.shard_count = shard_count;
    p.comm_group = comm_group;
    return p;
}

inline ShardSpec make_shard(const char* axis, std::uint64_t range_begin, std::uint64_t range_end) noexcept {
    ShardSpec s;
    s.axis = axis;
    s.range_begin = range_begin;
    s.range_end = range_end;
    return s;
}

// 基础设施服务表（runtime/设备拓扑/流/通信、memory、policy、artifact、ace_backend、诊断）。
// 由框架实现并注入；不属于模块接口，不注册 module id。
inline constexpr std::uint32_t kHostServicesApiVersion = 1;

struct HostServices {
    std::uint32_t api_version = kHostServicesApiVersion;
    void* runtime = nullptr;
    void* memory = nullptr;
    void* policy = nullptr;
    void* artifact = nullptr;
    void* comm = nullptr;
    void* diagnostics = nullptr;
};

struct CreateArgs {
    const HostServices* host = nullptr;
    const void* config = nullptr;
    std::uint64_t config_bytes = 0;
    const void* artifact = nullptr;
    const void* policy = nullptr;
    const void* parent = nullptr;
    const DevicePlacement* placement = nullptr;   // 单设备时 device_count=1, rank=0
    const ShardSpec* shard = nullptr;
};

struct CreateResult {
    Instance instance = nullptr;
    std::uint32_t status = kOk;
    char error[256] = {};
};

struct TensorPort {
    void* data = nullptr;
    std::uint64_t bytes = 0;
};

struct ComputeCall {
    OpId op = 0;
    const TensorPort* inputs = nullptr;
    std::uint16_t input_count = 0;
    TensorPort* outputs = nullptr;
    std::uint16_t output_count = 0;
    void* stream = nullptr;      // HostServices 提供的不透明设备流
    const void* exec = nullptr;  // 通用执行上下文（轮次/行/位置/层范围/阶段/流集合等）
    const void* policy = nullptr;
    void* observer = nullptr;
    const void* args = nullptr;  // 模块私有 op 参数的宿主桥接指针（由调用方按 op 契约准备；过渡/桥接用）
};

struct ModuleInterface {
    const ModuleSchema& (*describe)() noexcept;
    CreateResult (*create)(const CreateArgs&) noexcept;
    void (*destroy)(Instance) noexcept;
    std::uint32_t (*compute)(Instance, const ComputeCall&) noexcept;
};

// 根程序/模块调用的统一命令行参数（供 qwen4 模型模块 run_cli 入口桥接使用）。
struct ProgramArgs {
    int argc = 0;
    char** argv = nullptr;
};

// 无状态内核模块（gemm/quantization/elementwise/sampler/speculative_decoding）的统一 op 参数。
// 作为 ComputeCall::args 传入；调用方只填当前 op 需要字段，其余保持默认值。
// kind 子类型约定写在对应模块的 schema/op 名称与 docs/MODULE_ARCHITECTURE.md。
struct KernelOpArgs {
    int64_t n = 0;                  // 元素数 / 行数 / 块数（按 op 解释）
    int64_t n_in = 0;               // GEMV 输入宽度
    int64_t n_out = 0;              // GEMV 输出宽度 / 词表大小
    int64_t rows = 0;               // 批量行数（gemm）或 token 行数（sample）
    int64_t cols = 0;               // 列宽（rms_norm / sample history 等）
    int32_t kind = 0;               // op 子类型选择
    int32_t code_bits = 0;          // S-form: 2/4/8
    int32_t code_bias = 0;          // S-form: 整数域偏置
    int32_t group_elems = 0;        // S-form: 每组 scale 元素数
    int32_t codebook = 0;           // S-form: 0=Affine, 1=Iq4Nl
    int32_t has_offset = 0;         // S-form: 是否有 offset 平面
    int32_t act_kind = 0;           // S-form: 激活契约 0=Q8_0, 1=Q8_K
    int32_t threads_per_row = 32;   // S2 GEMV 每行线程数
    int32_t n_q = 0;                // 投机验证：草稿概率行数
    int32_t cap = 0;                // 草稿采样 ring 容量
    int32_t step = 0;               // 草稿采样链步号
    int32_t top_k = 0;              // 采样参数
    int32_t min_keep = 1;
    int32_t penalty_last_n = 0;
    int32_t history_len = 0;
    int32_t greedy = 0;
    float scalar = 0.0f;            // scale / 通用标量
    float eps = 0.0f;               // rms_norm epsilon
    float top_p = 0.95f;
    float min_p = 0.0f;
    float temperature = 1.0f;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;
    uint64_t counter = 0;
    int32_t gumbel = 0;
    const float* logit_bias = nullptr;
};

// 每个计算模块只定义唯一入口函数（统一签名/宏），无模块专属公共头。
#define STRATA_MODULE_ENTRY(id, interface_expr)                                   \
    extern "C" const ::strata::module::ModuleInterface*                           \
    strata_module_entry_##id() noexcept { return &(interface_expr); }

// 统一获取接口：按计算模块 id 解析到模块入口（构建期扫描 src/modules/* 生成索引）。
const ModuleInterface* get(ModuleId id) noexcept;
const ModuleInterface& require(ModuleId id);
// 模块枚举：框架级模型选择与编排遍历已链接模块，无需知道具体模型 id。
std::size_t module_count() noexcept;
const ModuleInterface* module_at(std::size_t index) noexcept;

// 通过统一模块接口调用宿主桥接 op（过渡期用于把既有 C++ 宿主调用点统一路由到模块 compute）。
// 模块实现按 op 契约解释 args；无状态/桥接块模块可使用空实例。
std::uint32_t invoke(ModuleId id, const char* op, const void* args, void* stream = nullptr) noexcept;

inline OpId op_id(const ModuleSchema& schema, const char* name) noexcept {
    for (std::uint16_t i = 0; i < schema.op_count; ++i) {
        const char* s = schema.ops[i].name;
        const char* n = name;
        while (*s && *n && *s == *n) {
            ++s;
            ++n;
        }
        if (*s == 0 && *n == 0) return schema.ops[i].id;
    }
    return 0;
}

}  // namespace strata::module
