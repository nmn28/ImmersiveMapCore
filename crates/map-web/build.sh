#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "==> Building map-web WASM (release, target=web)..."
wasm-pack build --target web --release --out-dir pkg

TSC_BIN="${TSC_BIN:-}"
if [[ -z "$TSC_BIN" ]]; then
  if command -v tsc >/dev/null 2>&1; then
    TSC_BIN="tsc"
  elif [[ -x "$SCRIPT_DIR/../../../endureweb/node_modules/.bin/tsc" ]]; then
    TSC_BIN="$SCRIPT_DIR/../../../endureweb/node_modules/.bin/tsc"
  else
    echo "Error: tsc not found in PATH or endureweb/node_modules/.bin/tsc" >&2
    exit 1
  fi
fi

echo "==> Typechecking & compiling TypeScript adapter..."
"$TSC_BIN" --project "$SCRIPT_DIR/tsconfig.json" --noEmit
"$TSC_BIN" --project "$SCRIPT_DIR/tsconfig.json"

echo "==> Copying WASM bindings alongside dist/..."
cp "$SCRIPT_DIR/pkg/map_web.js" "$SCRIPT_DIR/dist/map_web.js"
cp "$SCRIPT_DIR/pkg/map_web.d.ts" "$SCRIPT_DIR/dist/map_web.d.ts"
cp "$SCRIPT_DIR/pkg/map_web_bg.wasm" "$SCRIPT_DIR/dist/map_web_bg.wasm"
cp "$SCRIPT_DIR/pkg/map_web_bg.wasm.d.ts" "$SCRIPT_DIR/dist/map_web_bg.wasm.d.ts"

RAW_BYTES=$(wc -c < "$SCRIPT_DIR/dist/map_web_bg.wasm" | tr -d ' ')
GZIP_BYTES=$(gzip -c "$SCRIPT_DIR/dist/map_web_bg.wasm" | wc -c | tr -d ' ')
echo "==> Done! map_web_bg.wasm: raw=${RAW_BYTES} bytes, gzip=${GZIP_BYTES} bytes"
