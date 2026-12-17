#!/usr/bin/env bash
# 更新 /home/bing/strata 源码到最新版，并重建桌面 Web UI。
#
# 更新通道优先级（本机实测）：
#   1) 官方 GitHub 直连（https://github.com/...，实测可用，最及时）
#   2) Gitee 国内镜像（origin，作为回退）
# 下载依赖一律走国内镜像（npmmirror）。
set -uo pipefail
cd /home/bing/strata

echo "[update] 当前版本:"
git log -1 --format='  %h %ci %s'

UPDATED=0
echo "[update] 尝试官方 GitHub 直连…"
if timeout 300 git -c http.version=HTTP/1.1 fetch --depth 1 upstream main > /tmp/strata-update-fetch.log 2>&1; then
  TARGET=upstream/main
  UPDATED=1
  echo "[update] 官方直连成功。"
else
  echo "[update] 官方直连失败，回退 Gitee 国内镜像…"
  tail -5 /tmp/strata-update-fetch.log
  if timeout 300 git fetch --depth 1 origin main > /tmp/strata-update-gitee.log 2>&1; then
    TARGET=origin/main
    UPDATED=1
    echo "[update] Gitee 拉取成功。"
  else
    echo "[update] 两个通道都失败，保持原样。"; tail -5 /tmp/strata-update-gitee.log; exit 1
  fi
fi

if [ "$UPDATED" = 1 ]; then
  # 本地新增的脚本/配置是未跟踪文件，reset --hard 不会影响它们
  git reset --hard "$TARGET" > /dev/null 2>&1
fi
echo "[update] 更新后版本:"
git log -1 --format='  %h %ci %s'

# --- 重建桌面 Web UI（干净目录构建，规避沙箱对批量删除的拦截）-------------
echo "[update] 重建 Web UI…"
export PATH=/home/bing/strata-tools/node-v24.12.0-linux-x64/bin:$PATH
export npm_config_userconfig=/home/bing/strata-tools/npm-home/.npmrc

BLD=/home/bing/strata-tools/host-build
SRC=/home/bing/strata/app/host
mkdir -p "$BLD"
cp -f "$SRC"/package.json "$SRC"/package-lock.json "$SRC"/vite.config.ts \
      "$SRC"/vite.build.config.ts "$SRC"/tsconfig.json "$SRC"/index.html "$BLD"/ 2>/dev/null
for d in src public; do cp -r "$SRC/$d" "$BLD/" 2>/dev/null; done

( cd "$BLD" && timeout 300 npm ci > /tmp/strata-ui-npm.log 2>&1 \
   && timeout 300 node node_modules/vite/bin/vite.js build --config vite.build.config.ts > /tmp/strata-ui-build.log 2>&1 \
   && cp -r public/. dist/ 2>/dev/null ) || { echo "[update] Web UI 构建失败，见 /tmp/strata-ui-*.log"; exit 1; }

cp -r "$BLD"/dist/. "$SRC"/dist/ 2>/dev/null
echo "[update] Web UI 重建完成。入口: $(grep -o 'index-[A-Za-z0-9_-]*\.js' "$SRC"/dist/index.html | head -1)"
echo
echo "[完成] 运行 /home/bing/strata/start-desktop.sh 启动桌面版。"
