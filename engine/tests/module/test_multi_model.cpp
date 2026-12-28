// tests/module/test_multi_model.cpp - 通用根模型选择、模型族绑定与模型无关轮次编排。
#include "strata/artifact/model_family.hpp"
#include "strata/framework/bootstrap.hpp"
#include "strata/scheduler/orchestrator.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata;
using namespace strata::module;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            ++g_failures;                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);    \
        }                                                                         \
    } while (0)

struct FakeModelState {
    int calls = 0;
    std::int64_t last_pos0 = -1;
    std::int64_t last_rows = -1;
    compute::RoundKind last_kind = compute::RoundKind::Decode;
    const char* id = "";
};

// 两个不同 id / 不同 op 编号的模型模块，验证编排器完全通过 schema 契约工作。
template <int BaseOp>
struct FakeModel {
    static const OpDesc* ops() {
        static const OpDesc kOps[] = {
            {BaseOp + 1, "run_cli", nullptr, 0, nullptr, 0, nullptr, 0, kOpExternal},
            {BaseOp + 2, "prefill", nullptr, 0, nullptr, 0, nullptr, 0, kOpStateful},
            {BaseOp + 3, "decode", nullptr, 0, nullptr, 0, nullptr, 0, kOpStateful},
        };
        return kOps;
    }
    static const ModuleSchema& schema() noexcept {
        static const ModuleSchema kSchema{ "fake", Category::Model, 1, ops(), 3,
                                           nullptr, 0, nullptr, 0, nullptr, 0, kParallelNone };
        return kSchema;
    }
    static CreateResult create(const CreateArgs&) noexcept { return CreateResult{reinterpret_cast<Instance>(1), kOk, {}}; }
    static void destroy(Instance) noexcept {}
    static std::uint32_t compute(Instance h, const ComputeCall& call) noexcept {
        auto* st = reinterpret_cast<FakeModelState*>(h);
        if (st == nullptr) return kInvalidArgument;
        ++st->calls;
        const auto* ctx = static_cast<const scheduler::RoundExecContext*>(call.exec);
        if (ctx != nullptr && ctx->magic == scheduler::kRoundExecContextMagic) {
            st->last_pos0 = ctx->pos0;
            st->last_rows = ctx->rows;
            st->last_kind = ctx->kind;
        }
        return kOk;
    }
    static const ModuleInterface& iface() {
        static const ModuleInterface kIface{schema, create, destroy, compute};
        return kIface;
    }
};

}  // namespace

int main() {
    // 1. 模块枚举与 get 一致
    CHECK(module_count() > 0, "module_count() > 0");
    for (std::size_t i = 0; i < module_count(); ++i) {
        const ModuleInterface* m = module_at(i);
        CHECK(m != nullptr && m == get(m->describe().id), "module_at matches get");
    }

    // 2. 根模型自动选择与显式选择
    char arg0[] = "strata";
    char* default_argv[] = {arg0};
    char err[128] = {};
    const ModuleInterface* root = framework::select_root_model(1, default_argv, err, sizeof err);
    CHECK(root != nullptr && std::strcmp(root->describe().id, "qwen4") == 0, "auto-selects single runnable root model");

    char* explicit_argv[] = {const_cast<char*>("strata"), const_cast<char*>("--model"), const_cast<char*>("qwen4")};
    CHECK(framework::select_root_model(3, explicit_argv, err, sizeof err) == root, "--model selects root model");

    char* bad_argv[] = {const_cast<char*>("strata"), const_cast<char*>("--model"), const_cast<char*>("gemm")};
    CHECK(framework::select_root_model(3, bad_argv, err, sizeof err) == nullptr &&
          std::strstr(err, "runnable root model") != nullptr, "non-model module refused");

    char* arch_argv[] = {const_cast<char*>("strata"), const_cast<char*>("--model"), const_cast<char*>("qwen4exp")};
    CHECK(framework::select_root_model(3, arch_argv, err, sizeof err) == root, "--model accepts family arch name");
    char* eq_argv[] = {const_cast<char*>("strata"), const_cast<char*>("--model=qwen4exp")};
    CHECK(framework::select_root_model(2, eq_argv, err, sizeof eq_argv) == root, "--model=<arch> selects root model");
    // run_root_model 剥离 --model 并把 --version 交给模型 CLI，无需 GPU。
    char* cli_v[] = {const_cast<char*>("strata"), const_cast<char*>("--model"), const_cast<char*>("qwen4exp"), const_cast<char*>("--version")};
    CHECK(framework::run_root_model(4, cli_v) == 0, "run_root_model strips --model and runs model CLI --version");
    char* cli_eq[] = {const_cast<char*>("strata"), const_cast<char*>("--model=qwen4"), const_cast<char*>("--version")};
    CHECK(framework::run_root_model(3, cli_eq) == 0, "run_root_model strips --model=<id>");

    // 3. 模型族绑定表与 --families 同源
    CHECK(model_family_runs(ModelFamily::Qwen4Exp), "qwen4exp is runnable");
    CHECK(!model_family_runs(ModelFamily::Qwen35Moe), "unlinked family refused");
    CHECK(model_family_runnable_list() == "qwen4exp", "runnable family list matches binding table");
    char fam[16] = {};
    CHECK(framework::write_runnable_families(fam, sizeof fam) == 8 && std::strcmp(fam, "qwen4exp") == 0,
          "write_runnable_families produces NUL-terminated list");
    CHECK(framework::is_runnable_family_arch("qwen4exp"), "arch lookup works");
    CHECK(!framework::is_runnable_family_arch("hy_v4_flash"), "unknown arch refused");

    // 4. 通用轮次编排器驱动两个不同模型（相同编排代码，不同 op 编号）
    FakeModelState alpha{}, beta{};
    auto run_fake = [](const ModuleInterface& iface, FakeModelState& st, compute::RoundKind kind,
                       std::int64_t pos0, std::int64_t rows) {
        compute::RoundPlan round;
        round.kind = kind;
        round.pos0 = pos0;
        round.rows = rows;
        round.layer_lo = 0;
        round.layer_hi = 40;
        TensorPort tok{nullptr, 0}, pos{nullptr, 0}, out{nullptr, 0};
        return scheduler::execute_round(iface, reinterpret_cast<Instance>(&st),
                                        round, tok, pos, out);
    };
    CHECK(run_fake(FakeModel<10>::iface(), alpha, compute::RoundKind::Prefill, 0, 8) == kOk,
          "orchestrator drives fake model alpha prefill");
    CHECK(run_fake(FakeModel<100>::iface(), beta, compute::RoundKind::Decode, 17, 1) == kOk,
          "orchestrator drives fake model beta decode");
    CHECK(alpha.calls == 1 && alpha.last_pos0 == 0 && alpha.last_rows == 8 &&
          alpha.last_kind == compute::RoundKind::Prefill, "alpha context propagated");
    CHECK(beta.calls == 1 && beta.last_pos0 == 17 && beta.last_rows == 1 &&
          beta.last_kind == compute::RoundKind::Decode, "beta context propagated");

    // 5. execute_tick 批量分派
    scheduler::ModelOrchestrator orch(FakeModel<10>::iface(), reinterpret_cast<Instance>(&alpha),
                                      compute::DeviceTopology::single(40));
    compute::RequestCursor c;
    c.request = 1;
    c.slot = 0;
    c.pos = 0;
    c.prefill_left = 4;
    compute::SchedulePolicy pol;
    pol.prefill_chunk = 4;
    pol.prefill_rows = 4;
    pol.verify = false;
    compute::TickPlan tick = orch.plan({c}, pol);
    int dispatched = 0;
    const auto dispatcher = +[](const compute::RoundPlan&, ComputeCall& call, void* user) noexcept -> Status {
        ++*static_cast<int*>(user);
        return call.op != 0 ? kOk : kNotSupported;
    };
    CHECK(orch.execute_tick(tick, dispatcher, &dispatched) == kOk && dispatched == 1,
          "execute_tick dispatches planned round");

    std::printf("multi_model: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
