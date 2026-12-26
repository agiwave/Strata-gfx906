// src/program/main.cpp - 宿主程序入口：只通过统一模块接口调用根模型模块 qwen4。
#include "strata/module/module.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    using namespace strata::module;
    const ModuleInterface* model = get("qwen4");
    if (model == nullptr) {
        std::fprintf(stderr, "strata: root module 'qwen4' is not linked\n");
        return 1;
    }
    CreateArgs cargs;
    CreateResult inst = model->create(cargs);
    if (inst.status != kOk || inst.instance == nullptr) {
        std::fprintf(stderr, "strata: failed to create model module: %s\n", inst.error);
        return 1;
    }
    const OpId run_op = op_id(model->describe(), "run_cli");
    ProgramArgs pa{argc, argv};
    ComputeCall call;
    call.op = run_op;
    call.exec = &pa;
    const std::uint32_t st = model->compute(inst.instance, call);
    model->destroy(inst.instance);
    return st == kOk ? 0 : 1;
}
