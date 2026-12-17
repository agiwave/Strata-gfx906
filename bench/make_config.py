#!/usr/bin/env python3
"""生成生效运行配置：基础配置 + 调优文件（env / user_args）+ 引擎日志字段。

调优文件（tuning/<name>.json）只写需要覆盖的部分：
    {"env": {"STRATA_XXX": "1"}, "user_args": ["--prefill", "auto"]}
合并规则：
    - env：调优文件的键覆盖基础配置的同名键（基础配置的键保留）。
    - user_args：追加到基础配置的 user_args 之后；serve 的 engine_args 会用
      user_args.merge 把同名 flag 的整组参数替换到 args 之上（官方机制）。
    - log：始终设为 logs/engine.log（引擎 stderr 计速行的落盘位置，A/B 对比依赖它）。

用法：make_config.py <基础配置.json> <调优文件.json|_-> <输出.json>
"""
import json
import os
import sys

LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "engine.log")


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    base_path, tuning_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(base_path, encoding="utf-8") as f:
        cfg = json.load(f)
    tune = {}
    if tuning_path != "-" and tuning_path:
        with open(tuning_path, encoding="utf-8") as f:
            tune = json.load(f)

    env = dict(cfg.get("env") or {})
    for k, v in (tune.get("env") or {}).items():
        env[str(k)] = str(v)
    cfg["env"] = env

    ua = list(cfg.get("user_args") or []) + list(tune.get("user_args") or [])
    if ua:
        cfg["user_args"] = ua

    cfg["log"] = LOG_PATH

    # 可选：STRATA_ENGINE_EXE 覆盖引擎可执行文件路径（用于对比不同构建，如 -O3）
    exe_override = os.environ.get("STRATA_ENGINE_EXE")
    if exe_override:
        cfg["exe"] = exe_override

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    applied = ", ".join(sorted((tune.get("env") or {}).keys())) or "（无 env 覆盖）"
    print(f"[make_config] 基础={base_path} 调优={tuning_path} -> {out_path}")
    print(f"[make_config] env 覆盖: {applied}")
    if tune.get("user_args"):
        print(f"[make_config] user_args 追加: {' '.join(tune['user_args'])}")


if __name__ == "__main__":
    main()