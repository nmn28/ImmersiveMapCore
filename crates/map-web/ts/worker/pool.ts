// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

/**
 * Web Worker pool for vector tile parsing and terrain DEM decoding, ported
 * directly from `ImmersiveMapWeb/packages/immersive-map/src/worker/pool.ts`.
 *
 * - Each worker instantiates the same `map_web_bg.wasm` (no SharedArrayBuffer /
 *   COOP / COEP needed) and caches `MapStyleRuntime` + `TileMvtParser` per
 *   `(style_revision, deepest_zoom)`.
 * - Vector tiles route by 8×8 block (`(x >> 3)`, `(y >> 3)`) so neighboring
 *   tiles hit the same worker & PMTiles leaf directory cache.
 * - Terrain tiles route by their own `(z, x, y)` address.
 * - PMTiles index/directory range reads are deduplicated across all workers via
 *   a shared main-thread `ArchiveDirectoryCache`.
 * - Prepared tiles (`IMPT`) and decoded terrain (`IMTR`) return as zero-copy
 *   Transferable `ArrayBuffer`s.
 */

import type {
  ArchiveRange,
  ExternalTerrainJob,
  ExternalTileJob,
  FromWorker,
  TerrainWorkerOutcome,
  TileCoord,
  TileWorkerOutcome,
  ToWorker,
} from './protocol.js';
import { workerFailure } from './worker-failure.js';

/** Resolves the worker pool size (`default = min(4, max(1, hardwareConcurrency - 1))`; `0` disables). */
export function defaultWorkerPoolSize(requested?: number): number {
  if (requested === 0) return 0;
  if (typeof requested === 'number' && Number.isFinite(requested) && requested > 0) {
    return Math.min(8, Math.floor(requested));
  }
  const cores =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;
  return Math.min(4, Math.max(1, cores - 1));
}

interface DirectoryEntry {
  readonly source: string;
  readonly range: Promise<ArchiveRange>;
  etag: string | undefined;
  settled: boolean;
}

function normalizedETag(raw: string | null): string | undefined {
  if (!raw || raw.startsWith('W/')) return undefined;
  return raw;
}

async function fetchArchiveRange(
  url: string,
  requestHeaders: Readonly<Record<string, string>>,
  offset: number,
  length: number,
  expectedETag: string | undefined,
  allowShort: boolean,
): Promise<ArchiveRange> {
  const headers: Record<string, string> = {
    ...requestHeaders,
    Range: `bytes=${offset}-${offset + Math.max(1, length) - 1}`,
  };
  const resp = await fetch(url, { headers });
  if (resp.status !== 200 && resp.status !== 206) {
    throw new Error(`PMTiles directory range ${url} answered ${resp.status}`);
  }
  const etag = normalizedETag(resp.headers.get('ETag'));
  if (expectedETag !== undefined && etag !== undefined && etag !== expectedETag) {
    throw new Error(`PMTiles archive replaced (${expectedETag} -> ${etag})`);
  }
  const body = new Uint8Array(await resp.arrayBuffer());
  const sliced =
    resp.status === 200 && offset > 0
      ? body.slice(offset, offset + length)
      : body.byteLength > length
        ? body.slice(0, length)
        : body;
  if (!allowShort && sliced.byteLength < length) {
    throw new Error(`PMTiles directory short read (${sliced.byteLength} < ${length})`);
  }
  return { bytes: sliced, etag };
}

/**
 * Shared main-thread LRU cache of PMTiles header & leaf directory range reads,
 * mirroring `ImmersiveMapWeb`'s `ArchiveDirectoryCache` so all workers share
 * one HTTP request per directory range.
 */
export class ArchiveDirectoryCache {
  private readonly entries = new Map<string, DirectoryEntry>();

  constructor(private readonly capacity = 48) {}

  read(
    source: string,
    requestHeaders: Readonly<Record<string, string>>,
    offset: number,
    length: number,
    expectedETag: string | undefined,
    allowShort: boolean,
  ): Promise<ArchiveRange> {
    const key = `${source}\n${offset}\n${length}`;
    const kept = this.entries.get(key);
    if (kept !== undefined) {
      this.entries.delete(key);
      this.entries.set(key, kept);
      return kept.range;
    }
    const range = fetchArchiveRange(source, requestHeaders, offset, length, expectedETag, allowShort);
    const entry: DirectoryEntry = { source, range, etag: undefined, settled: false };
    this.entries.set(key, entry);
    range.then(
      (answered) => {
        entry.etag = answered.etag;
        entry.settled = true;
      },
      () => {
        if (this.entries.get(key) === entry) this.entries.delete(key);
      },
    );
    for (const oldest of this.entries.keys()) {
      if (this.entries.size <= this.capacity) break;
      this.entries.delete(oldest);
    }
    return range;
  }

  reset(source: string, staleETag: string | undefined): void {
    for (const [key, entry] of this.entries) {
      if (
        entry.source === source &&
        entry.settled &&
        (staleETag === undefined || entry.etag === staleETag)
      ) {
        this.entries.delete(key);
      }
    }
  }
}

export interface TileWorkerPoolOptions {
  readonly size: number;
  readonly wasmUrl: string;
  readonly configJson: string;
  readonly boldJson?: string;
  readonly thinJson?: string;
  readonly requestHeaders?: Readonly<Record<string, string>>;
}

export interface TileJobResult {
  readonly tile: TileCoord;
  readonly styleRevision: number;
  readonly outcome: TileWorkerOutcome;
}

export interface TerrainJobResult {
  readonly tile: TileCoord;
  readonly outcome: TerrainWorkerOutcome;
}

type Pending = {
  readonly resolve: (message: FromWorker) => void;
  readonly reject: (error: Error) => void;
  readonly worker: number;
};

export class TileWorkerPool {
  readonly ready: Promise<void>;
  onArchiveDepth: ((maxZoom: number) => void) | undefined;

  private readonly workers: Worker[] = [];
  private readonly pending = new Map<number, Pending>();
  private readonly failures = new Map<number, Error>();
  private readonly directories = new ArchiveDirectoryCache();
  private readonly requestHeaders: Readonly<Record<string, string>>;
  private nextId = 1;
  private disposed = false;

  constructor(options: TileWorkerPoolOptions) {
    this.requestHeaders = options.requestHeaders ?? {};
    const size = Math.max(1, options.size);
    const readies: Promise<void>[] = [];

    for (let index = 0; index < size; index++) {
      // Literal `new URL('./tile-worker.js', import.meta.url)` is required for
      // Webpack 5 / Next.js / Vite static worker bundling.
      const worker = new Worker(new URL('./tile-worker.js', import.meta.url), {
        type: 'module',
        name: `tiles-${index}`,
      });
      readies.push(
        new Promise<void>((resolve, reject) => {
          worker.addEventListener('message', (event: MessageEvent<FromWorker>) => {
            const message = event.data;
            if (message.type === 'ready') {
              resolve();
            } else if (message.type === 'init-error') {
              reject(new Error(message.message));
            } else if (message.type === 'directory') {
              this.readDirectory(worker, message);
            } else if (message.type === 'directoryReset') {
              this.directories.reset(message.url, message.staleETag);
            } else if (message.type === 'archiveDepth') {
              this.onArchiveDepth?.(message.maxZoom);
            } else {
              this.receive(message);
            }
          });
          worker.addEventListener('error', (event) => {
            event.preventDefault();
            const error = workerFailure('tile worker', event);
            reject(error);
            this.fail(index, error);
          });
        }),
      );
      worker.postMessage({
        type: 'init',
        wasmUrl: options.wasmUrl,
        configJson: options.configJson,
        boldJson: options.boldJson,
        thinJson: options.thinJson,
        requestHeaders: this.requestHeaders,
      } satisfies ToWorker);
      this.workers.push(worker);
    }

    this.ready = Promise.all(readies).then(() => undefined);
  }

  get workerCount(): number {
    return this.workers.length;
  }

  /** Broadcasts updated parse settings (and optional baked label JSONs) to all workers. */
  updateStyle(configJson: string, boldJson?: string, thinJson?: string): void {
    if (this.disposed) return;
    const msg: ToWorker = { type: 'style', configJson, boldJson, thinJson };
    for (const worker of this.workers) {
      worker.postMessage(msg);
    }
  }

  /** Fetches, inflates, and parses a vector tile on its 8×8 block worker. */
  async loadTile(job: ExternalTileJob, signal?: AbortSignal): Promise<TileJobResult> {
    const tile: TileCoord = { z: job.z, x: job.x, y: job.y };
    const workerIdx = this.workerOf(tile);
    const answer = await this.call(
      workerIdx,
      (id) => ({
        type: 'loadTile',
        id,
        tile,
        url: job.url,
        isPmtiles: job.isPmtiles,
        styleRevision: job.styleRevision,
      }),
      signal,
    );
    if (answer.type !== 'tile') {
      throw new Error(`unexpected tile worker answer: ${answer.type}`);
    }
    if (answer.outcome === 'ready') {
      return {
        tile: answer.tile,
        styleRevision: answer.styleRevision,
        outcome: { outcome: 'ready', prepared: answer.prepared, parseMs: answer.parseMs },
      };
    }
    if (answer.outcome === 'missing') {
      return {
        tile: answer.tile,
        styleRevision: answer.styleRevision,
        outcome: { outcome: 'missing' },
      };
    }
    return {
      tile: answer.tile,
      styleRevision: answer.styleRevision,
      outcome: { outcome: 'failed', message: answer.message },
    };
  }

  /** Fetches and decodes a terrain DEM tile (halves + sky occlusion) on a worker. */
  async loadTerrain(job: ExternalTerrainJob, signal?: AbortSignal): Promise<TerrainJobResult> {
    const tile: TileCoord = { z: job.z, x: job.x, y: job.y };
    const workerIdx = this.terrainWorkerOf(tile);
    const answer = await this.call(
      workerIdx,
      (id) => ({
        type: 'loadTerrain',
        id,
        tile,
        url: job.url,
        encoding: job.encoding,
      }),
      signal,
    );
    if (answer.type !== 'terrain') {
      throw new Error(`unexpected terrain worker answer: ${answer.type}`);
    }
    if (answer.outcome === 'ready') {
      return {
        tile: answer.tile,
        outcome: { outcome: 'ready', terrain: answer.terrain, decodeMs: answer.decodeMs },
      };
    }
    if (answer.outcome === 'missing') {
      return { tile: answer.tile, outcome: { outcome: 'missing' } };
    }
    return { tile: answer.tile, outcome: { outcome: 'failed', message: answer.message } };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const worker of this.workers) {
      try {
        worker.postMessage({ type: 'dispose' } satisfies ToWorker);
      } catch {
        // Ignore postMessage failure on terminated worker
      }
      worker.terminate();
    }
    this.workers.length = 0;
    const stopErr = new Error('the tile workers stopped');
    for (const pending of this.pending.values()) pending.reject(stopErr);
    this.pending.clear();
  }

  /** 8×8 block routing (literal port of `ImmersiveMapWeb`'s `WorkerTilePipeline.workerOf`). */
  workerOf(tile: TileCoord): number {
    const hash =
      (((tile.x >> 3) * 73856093) ^ ((tile.y >> 3) * 19349663) ^ (tile.z * 83492791)) >>> 0;
    return hash % this.workers.length;
  }

  /** Terrain tile routing by its own address (`WorkerTilePipeline.terrainWorkerOf`). */
  terrainWorkerOf(tile: TileCoord): number {
    const hash =
      (Math.imul(tile.x, 73856093) ^ Math.imul(tile.y, 19349663) ^ Math.imul(tile.z, 83492791)) >>> 0;
    return hash % this.workers.length;
  }

  private readDirectory(
    worker: Worker,
    message: Extract<FromWorker, { type: 'directory' }>,
  ): void {
    const { request } = message;
    this.directories
      .read(
        message.url,
        this.requestHeaders,
        message.offset,
        message.length,
        message.expectedETag,
        message.allowShort,
      )
      .then(
        ({ bytes, etag }) => {
          const own = bytes.byteLength === bytes.buffer.byteLength ? bytes : bytes.slice();
          worker.postMessage({ type: 'directory', request, bytes: own, etag } satisfies ToWorker);
        },
        (error: unknown) => {
          worker.postMessage({
            type: 'directoryError',
            request,
            message: String(error),
          } satisfies ToWorker);
        },
      );
  }

  private call(
    workerIdx: number,
    make: (id: number) => ToWorker,
    signal?: AbortSignal,
  ): Promise<FromWorker> {
    if (this.disposed || this.workers.length === 0) {
      return Promise.reject(new Error('the tile workers stopped'));
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException('aborted', 'AbortError'));
        return;
      }
      const failure = this.failures.get(workerIdx);
      if (failure) {
        reject(failure);
        return;
      }
      this.pending.set(id, { resolve, reject, worker: workerIdx });
      if (signal) {
        signal.addEventListener(
          'abort',
          () => {
            if (!this.pending.has(id)) return;
            this.pending.delete(id);
            this.workers[workerIdx]?.postMessage({ type: 'cancel', id } satisfies ToWorker);
            reject(new DOMException('aborted', 'AbortError'));
          },
          { once: true },
        );
      }
      this.workers[workerIdx]!.postMessage(make(id));
    });
  }

  private fail(workerIdx: number, error: Error): void {
    this.failures.set(workerIdx, error);
    for (const [id, pending] of this.pending) {
      if (pending.worker !== workerIdx) continue;
      this.pending.delete(id);
      pending.reject(error);
    }
  }

  private receive(message: FromWorker): void {
    if (!('id' in message)) return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    this.pending.delete(message.id);
    if (message.type === 'error') pending.reject(new Error(message.message));
    else pending.resolve(message);
  }
}
