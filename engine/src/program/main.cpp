// src/program/main.cpp - 宿主程序入口：由框架自动选择并引导根模型模块（模型无关）。
#include "strata/framework/bootstrap.hpp"

int main(int argc, char** argv) {
    return strata::framework::run_root_model(argc, argv);
}
