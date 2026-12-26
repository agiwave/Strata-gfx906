# 构建与运行（源码）

## 依赖

- Linux x86_64，CMake ≥ 3.24，Ninja，支持 C++20 的编译器
- AgierCompute / ACE 构建产物：`/home/bing/agierCompute/build-main/lib/libace_core.so` 及后端插件
- 模型目录（默认）：`/home/bing/文档/Strata/Models/qwen4-35b-a3b`

ACE 根目录可用 CMake 参数覆盖：

```bash
cmake -S /home/bing/strata/engine -B /home/bing/strata/build-ace2 \
      -DSTRATA_ACE_ROOT=/home/bing/agierCompute
```

## 构建引擎

```bash
cd /home/bing/strata
cmake --build build-ace2 --target strata -j
```

首次配置：

```bash
cmake -S engine -B build-ace2
```

产品：`build-ace2/strata`。二进制通过 RPATH 指向 ACE 构建目录中的 `libace_core.so`。

## 启动服务

```bash
cd /home/bing/strata
export STRATA_CONFIG=/home/bing/strata/strata-gfx906-qwen4.json
export STRATA_ENGINE_EXE=/home/bing/strata/build-ace2/strata
export STRATA_NO_BROWSER=1
bash tools/start-chat.sh
```

- 默认监听 `127.0.0.1:8080`
- 配置会自动叠加 `tuning/best.json`；使用 `--no-tuning` 关闭，或 `--tuning FILE` 指定调优文件
- 模型与参数详见 [QWEN4_35B.md](QWEN4_35B.md)

## 冒烟验证

服务就绪后：

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud-q4-k-m","messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],"max_tokens":8,"temperature":0}'
```

期望回答包含 `4`。

## 常见问题

- **启动报 ACE 库找不到**：确认 `/home/bing/agierCompute/build-main/lib/libace_core.so` 存在，或重新设置 `-DSTRATA_ACE_BUILD_DIR=...` 后配置。
- **显存不足**：提高 `--vram-reserve-mib` 或降低 `--max-context` / `--kv-resident`。
- **模型路径不同**：修改 `strata-gfx906-qwen4.json` 中的 `pack`、`--native`、`--native-dense-gguf`、`--ple-gguf`、`--expert-profile`、`--draft-model` 路径。
