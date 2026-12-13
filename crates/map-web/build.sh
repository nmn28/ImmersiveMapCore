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
cp "$SCRIPT_DIR/pkg/map_web_bg.wasm.d.ts" "$SCRIPT_DIR/dist/map_web_bg.wasm.d.ts"

# Locate wasm-opt (PATH or wasm-pack binaryen cache)
WASM_OPT_BIN="${WASM_OPT_BIN:-}"
if [[ -z "$WASM_OPT_BIN" ]]; then
  if command -v wasm-opt >/dev/null 2>&1; then
    WASM_OPT_BIN="$(command -v wasm-opt)"
  else
    for candidate in \
      "$HOME/Library/Caches/.wasm-pack"/wasm-opt-*/bin/wasm-opt \
      "$HOME/.cache/.wasm-pack"/wasm-opt-*/bin/wasm-opt; do
      if [[ -x "$candidate" ]]; then
        WASM_OPT_BIN="$candidate"
        break
      fi
    done
  fi
fi

if [[ -n "$WASM_OPT_BIN" ]]; then
  echo "==> Optimizing WASM with wasm-opt -O3 --strip-debug ($WASM_OPT_BIN)..."
  "$WASM_OPT_BIN" -O3 --strip-debug \
    --enable-bulk-memory \
    --enable-nontrapping-float-to-int \
    --enable-sign-ext \
    --enable-mutable-globals \
    "$SCRIPT_DIR/pkg/map_web_bg.wasm" \
    -o "$SCRIPT_DIR/dist/map_web_bg.wasm"
else
  echo "Warning: wasm-opt not found; copying unoptimized pkg/map_web_bg.wasm" >&2
  cp "$SCRIPT_DIR/pkg/map_web_bg.wasm" "$SCRIPT_DIR/dist/map_web_bg.wasm"
fi

echo "==> Copying externalized label & tree assets to dist/assets/..."
ASSETS_DIR="$SCRIPT_DIR/dist/assets"
MAP_ASSETS_ROOT="$SCRIPT_DIR/../map-assets"
mkdir -p "$ASSETS_DIR"
cp "$MAP_ASSETS_ROOT/labels/atlas.webp" "$ASSETS_DIR/atlas.webp"
cp "$MAP_ASSETS_ROOT/labels/atlas_thin.webp" "$ASSETS_DIR/atlas_thin.webp"
cp "$MAP_ASSETS_ROOT/labels/poi_sprites.webp" "$ASSETS_DIR/poi_sprites.webp"
cp "$MAP_ASSETS_ROOT/labels/atlas.json" "$ASSETS_DIR/atlas.json"
cp "$MAP_ASSETS_ROOT/labels/atlas_thin.json" "$ASSETS_DIR/atlas_thin.json"
cp "$MAP_ASSETS_ROOT/trees/tree_broadleaf.immtree" "$ASSETS_DIR/tree_broadleaf.immtree"

RAW_BYTES=$(wc -c < "$SCRIPT_DIR/dist/map_web_bg.wasm" | tr -d ' ')
GZIP_BYTES=$(gzip -c "$SCRIPT_DIR/dist/map_web_bg.wasm" | wc -c | tr -d ' ')
if command -v brotli >/dev/null 2>&1; then
  BR_BYTES=$(brotli -c "$SCRIPT_DIR/dist/map_web_bg.wasm" | wc -c | tr -d ' ')
else
  BR_BYTES="n/a"
fi
echo "==> Done! map_web_bg.wasm: raw=${RAW_BYTES} bytes, gzip=${GZIP_BYTES} bytes, br=${BR_BYTES} bytes"
echo "==> External assets in dist/assets/:"
ls -l "$ASSETS_DIR"
