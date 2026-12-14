// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

/**
 * Dedicated tile & terrain Web Worker.
 *
 * Instantiates the exact same `map_web_bg.wasm` as the main thread (zero second
 * WASM download, no SharedArrayBuffer / COOP / COEP required) and runs all CPU-heavy
 * stages off the main thread:
 * - HTTP fetch (direct MVT URLs or PMTiles range requests via shared `ArchiveDirectoryCache`)
 * - Gzip inflation + MVT decode + buildings + labels + trees + 16-cell ground relief flattening
 *   through a cached `MapStyleRuntime` + `TileMvtParser` (rebuilt ONLY on style revision change!)
 * - Terrarium / Mapbox DEM PNG/WebP decode + half-float conversion + CPU sky occlusion
 * - Returns compact binary `IMPT` / `IMTR` payloads as zero-copy Transferable `ArrayBuffer`s.
 */

// @ts-ignore: ../map_web.js is copied alongside dist/ by build.sh
import initWasm, { WasmTileWorker } from '../map_web.js';
import type { ArchiveRange, FromWorker, TileCoord, ToWorker } from './protocol.js';

interface WorkerGlobalScopeLike {
  postMessage(message: FromWorker, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
  close(): void;
}

interface WasmTileWorkerInstance {
  configure(configJson: string): boolean;
  set_label_json(boldJson: string, thinJson: string): void;
  parser_build_count(): number;
  style_revision(): number;
  parse_tile(z: number, x: number, y: number, rawMvtBytes: Uint8Array): Uint8Array;
  decode_terrain_tile(
    z: number,
    x: number,
    y: number,
    encoding: string,
    imageBytes: Uint8Array,
  ): Uint8Array;
  pmtiles_open(url: string, headBytes: Uint8Array): string;
  pmtiles_set_root(url: string, rootBytes: Uint8Array): void;
  pmtiles_locate(url: string, z: number, x: number, y: number): string;
  pmtiles_add_leaf(url: string, offset: number, leafBytes: Uint8Array): void;
  pmtiles_reset(url: string): void;
  free(): void;
}

interface PmTilesOpenInfo {
  readonly rootOffset: number;
  readonly rootLength: number;
  readonly rootLoaded: boolean;
  readonly minZoom: number;
  readonly maxZoom: number;
}

type PmTilesLocateInfo =
  | { readonly kind: 'missing' }
  | { readonly kind: 'tile'; readonly offset: number; readonly length: number }
  | { readonly kind: 'needLeaf'; readonly offset: number; readonly length: number };

const INITIAL_FETCH_BYTES = 16_384;
const MAXIMUM_LEAF_FETCHES = 4;

const workerSelf = globalThis as unknown as WorkerGlobalScopeLike;

interface WorkerState {
  readonly wasm: WasmTileWorkerInstance;
  readonly headers: Readonly<Record<string, string>>;
  readonly openedArchives: Map<string, Promise<string | undefined>>;
  readonly archiveETags: Map<string, string | undefined>;
}

let settleState!: { resolve: (state: WorkerState) => void; reject: (error: unknown) => void };
const statePromise = new Promise<WorkerState>((resolve, reject) => {
  settleState = { resolve, reject };
});
statePromise.catch(() => undefined);

let settled = false;
let activeWasm: WasmTileWorkerInstance | null = null;
const inFlight = new Map<number, AbortController>();

let nextDirectoryRequest = 1;
const directoryRequests = new Map<
  number,
  { resolve: (range: ArchiveRange) => void; reject: (error: Error) => void }
>();

function post(message: FromWorker, transfer: Transferable[] = []): void {
  workerSelf.postMessage(message, transfer);
}

function ownBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
    return bytes.buffer as ArrayBuffer;
  }
  return bytes.slice().buffer as ArrayBuffer;
}

function readSharedDirectory(
  url: string,
  offset: number,
  length: number,
  expectedETag: string | undefined,
  allowShort: boolean,
): Promise<ArchiveRange> {
  return new Promise((resolve, reject) => {
    const request = nextDirectoryRequest++;
    directoryRequests.set(request, { resolve, reject });
    post({ type: 'directory', request, url, offset, length, expectedETag, allowShort });
  });
}

function normalizedETag(raw: string | null): string | undefined {
  if (!raw || raw.startsWith('W/')) return undefined;
  return raw;
}

async function ensurePmTilesOpen(s: WorkerState, url: string): Promise<string | undefined> {
  let pending = s.openedArchives.get(url);
  if (pending) return pending;
  pending = (async () => {
    const head = await readSharedDirectory(url, 0, INITIAL_FETCH_BYTES, undefined, true);
    const info = JSON.parse(s.wasm.pmtiles_open(url, head.bytes)) as PmTilesOpenInfo;
    if (!info.rootLoaded) {
      const root = await readSharedDirectory(
        url,
        info.rootOffset,
        info.rootLength,
        head.etag,
        false,
      );
      s.wasm.pmtiles_set_root(url, root.bytes);
    }
    s.archiveETags.set(url, head.etag);
    post({ type: 'archiveDepth', maxZoom: info.maxZoom });
    return head.etag;
  })().catch((err) => {
    s.openedArchives.delete(url);
    throw err;
  });
  s.openedArchives.set(url, pending);
  return pending;
}

async function fetchPmTilesTileBytes(
  s: WorkerState,
  url: string,
  tile: TileCoord,
  signal: AbortSignal,
): Promise<Uint8Array | null> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const etag = await ensurePmTilesOpen(s, url);
    let located: PmTilesLocateInfo | null = null;
    for (let depth = 0; depth <= MAXIMUM_LEAF_FETCHES; depth++) {
      const res = JSON.parse(s.wasm.pmtiles_locate(url, tile.z, tile.x, tile.y)) as PmTilesLocateInfo;
      if (res.kind === 'needLeaf') {
        const leaf = await readSharedDirectory(url, res.offset, res.length, etag, false);
        s.wasm.pmtiles_add_leaf(url, res.offset, leaf.bytes);
        continue;
      }
      located = res;
      break;
    }
    if (!located || located.kind === 'missing') return null;
    const headers: Record<string, string> = {
      ...s.headers,
      Range: `bytes=${located.offset}-${located.offset + Math.max(1, located.length) - 1}`,
    };
    const resp = await fetch(url, { headers, signal });
    const respETag = normalizedETag(resp.headers.get('ETag'));
    const replaced =
      resp.status === 412 ||
      resp.status === 416 ||
      (etag !== undefined && respETag !== undefined && respETag !== etag);
    if (replaced && attempt === 0) {
      s.wasm.pmtiles_reset(url);
      s.openedArchives.delete(url);
      s.archiveETags.delete(url);
      post({ type: 'directoryReset', url, staleETag: etag });
      continue;
    }
    if (resp.status === 204 || resp.status === 404 || resp.status === 410) {
      return null;
    }
    if (resp.status !== 200 && resp.status !== 206) {
      throw new Error(`PMTiles tile range ${url} answered ${resp.status}`);
    }
    const raw = new Uint8Array(await resp.arrayBuffer());
    return raw.byteLength > located.length ? raw.subarray(0, located.length) : raw;
  }
  return null;
}

async function handleLoadTile(
  id: number,
  tile: TileCoord,
  url: string,
  isPmtiles: boolean,
  styleRevision: number,
  signal: AbortSignal,
): Promise<void> {
  const s = await statePromise;
  let rawBytes: Uint8Array | null;
  if (isPmtiles) {
    rawBytes = await fetchPmTilesTileBytes(s, url, tile, signal);
  } else {
    const resp = await fetch(url, { headers: s.headers, signal });
    if (resp.status === 204 || resp.status === 404 || resp.status === 410) {
      rawBytes = null;
    } else if (!resp.ok) {
      post({
        type: 'tile',
        id,
        tile,
        styleRevision,
        outcome: 'failed',
        message: `${url} answered ${resp.status}`,
      });
      return;
    } else {
      rawBytes = new Uint8Array(await resp.arrayBuffer());
    }
  }
  if (signal.aborted) return;
  if (rawBytes === null || rawBytes.byteLength === 0) {
    post({ type: 'tile', id, tile, styleRevision, outcome: 'missing' });
    return;
  }
  const t0 = performance.now();
  const preparedBytes = s.wasm.parse_tile(tile.z, tile.x, tile.y, rawBytes);
  const parseMs = performance.now() - t0;
  const buf = ownBuffer(preparedBytes);
  const effectiveRevision = s.wasm.style_revision() || styleRevision;
  post(
    {
      type: 'tile',
      id,
      tile,
      styleRevision: effectiveRevision,
      outcome: 'ready',
      prepared: buf,
      parseMs,
    },
    [buf],
  );
}

async function handleLoadTerrain(
  id: number,
  tile: TileCoord,
  url: string,
  encoding: string,
  signal: AbortSignal,
): Promise<void> {
  const s = await statePromise;
  const resp = await fetch(url, { signal });
  if (signal.aborted) return;
  if (resp.status === 204 || resp.status === 404 || resp.status === 410) {
    post({ type: 'terrain', id, tile, outcome: 'missing' });
    return;
  }
  if (!resp.ok) {
    post({
      type: 'terrain',
      id,
      tile,
      outcome: 'failed',
      message: `${url} answered ${resp.status}`,
    });
    return;
  }
  const imageBytes = new Uint8Array(await resp.arrayBuffer());
  if (signal.aborted) return;
  const t0 = performance.now();
  let terrainBytes: Uint8Array;
  try {
    terrainBytes = s.wasm.decode_terrain_tile(tile.z, tile.x, tile.y, encoding, imageBytes);
  } catch {
    post({ type: 'terrain', id, tile, outcome: 'missing' });
    return;
  }
  const decodeMs = performance.now() - t0;
  const buf = ownBuffer(terrainBytes);
  post({ type: 'terrain', id, tile, outcome: 'ready', terrain: buf, decodeMs }, [buf]);
}

async function initialize(msg: Extract<ToWorker, { type: 'init' }>): Promise<WorkerState> {
  const wasmUrl = msg.wasmUrl || new URL('../map_web_bg.wasm', import.meta.url);
  await initWasm({ module_or_path: wasmUrl });
  const wasm = new WasmTileWorker() as unknown as WasmTileWorkerInstance;
  activeWasm = wasm;
  if (msg.boldJson && msg.thinJson) {
    wasm.set_label_json(msg.boldJson, msg.thinJson);
  }
  wasm.configure(msg.configJson);
  post({ type: 'ready' });
  return {
    wasm,
    headers: msg.requestHeaders ?? {},
    openedArchives: new Map(),
    archiveETags: new Map(),
  };
}

function runCancellable(id: number, work: (signal: AbortSignal) => Promise<void>): void {
  const controller = new AbortController();
  inFlight.set(id, controller);
  work(controller.signal)
    .catch((err: unknown) => {
      if (!controller.signal.aborted) {
        post({ type: 'error', id, message: String(err) });
      }
    })
    .finally(() => {
      inFlight.delete(id);
    });
}

workerSelf.onmessage = (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  switch (message.type) {
    case 'init':
      if (!settled) {
        settled = true;
        initialize(message).then(settleState.resolve, (err: unknown) => {
          settleState.reject(err);
          post({ type: 'init-error', message: String(err) });
        });
      }
      break;
    case 'style':
      void statePromise.then((s) => {
        if (message.boldJson && message.thinJson) {
          s.wasm.set_label_json(message.boldJson, message.thinJson);
        }
        s.wasm.configure(message.configJson);
      });
      break;
    case 'directory':
      directoryRequests.get(message.request)?.resolve({ bytes: message.bytes, etag: message.etag });
      directoryRequests.delete(message.request);
      break;
    case 'directoryError':
      directoryRequests.get(message.request)?.reject(new Error(message.message));
      directoryRequests.delete(message.request);
      break;
    case 'loadTile':
      runCancellable(message.id, (signal) =>
        handleLoadTile(
          message.id,
          message.tile,
          message.url,
          message.isPmtiles,
          message.styleRevision,
          signal,
        ),
      );
      break;
    case 'loadTerrain':
      runCancellable(message.id, (signal) =>
        handleLoadTerrain(message.id, message.tile, message.url, message.encoding, signal),
      );
      break;
    case 'cancel':
      inFlight.get(message.id)?.abort();
      break;
    case 'dispose':
      for (const c of inFlight.values()) c.abort();
      inFlight.clear();
      activeWasm?.free();
      activeWasm = null;
      workerSelf.close();
      break;
  }
};
