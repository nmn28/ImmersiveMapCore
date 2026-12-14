// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

/** Messages between the main-thread map loader and its tile Web Workers. */

export interface TileCoord {
  readonly z: number;
  readonly x: number;
  readonly y: number;
}

/** Pending vector-tile job drained from `MapWebEngine.drain_pending_tile_jobs_json`. */
export interface ExternalTileJob {
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly url: string;
  readonly isPmtiles: boolean;
  readonly maxZoom: number;
  readonly styleRevision: number;
}

/** Pending terrain-relief tile job drained from `MapWebEngine.drain_pending_terrain_jobs_json`. */
export interface ExternalTerrainJob {
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly url: string;
  readonly encoding: string;
}

/** Range bytes of a PMTiles directory answered by the shared `ArchiveDirectoryCache`. */
export interface ArchiveRange {
  readonly bytes: Uint8Array;
  readonly etag: string | undefined;
}

export type ToWorker =
  | {
      readonly type: 'init';
      readonly wasmUrl: string;
      readonly configJson: string;
      readonly boldJson?: string;
      readonly thinJson?: string;
      readonly requestHeaders?: Readonly<Record<string, string>>;
    }
  | {
      readonly type: 'style';
      readonly configJson: string;
      readonly boldJson?: string;
      readonly thinJson?: string;
    }
  | {
      readonly type: 'directory';
      readonly request: number;
      readonly bytes: Uint8Array;
      readonly etag: string | undefined;
    }
  | {
      readonly type: 'directoryError';
      readonly request: number;
      readonly message: string;
    }
  | {
      readonly type: 'loadTile';
      readonly id: number;
      readonly tile: TileCoord;
      readonly url: string;
      readonly isPmtiles: boolean;
      readonly styleRevision: number;
    }
  | {
      readonly type: 'loadTerrain';
      readonly id: number;
      readonly tile: TileCoord;
      readonly url: string;
      readonly encoding: string;
    }
  | { readonly type: 'cancel'; readonly id: number }
  | { readonly type: 'dispose' };

export type TileWorkerOutcome =
  | {
      readonly outcome: 'ready';
      readonly prepared: ArrayBuffer;
      readonly parseMs: number;
    }
  | { readonly outcome: 'missing' }
  | { readonly outcome: 'failed'; readonly message: string };

export type TerrainWorkerOutcome =
  | {
      readonly outcome: 'ready';
      readonly terrain: ArrayBuffer;
      readonly decodeMs: number;
    }
  | { readonly outcome: 'missing' }
  | { readonly outcome: 'failed'; readonly message: string };

export type FromWorker =
  | { readonly type: 'ready' }
  | { readonly type: 'init-error'; readonly message: string }
  | {
      readonly type: 'directory';
      readonly request: number;
      readonly url: string;
      readonly offset: number;
      readonly length: number;
      readonly expectedETag: string | undefined;
      readonly allowShort: boolean;
    }
  | {
      readonly type: 'directoryReset';
      readonly url: string;
      readonly staleETag: string | undefined;
    }
  | { readonly type: 'archiveDepth'; readonly maxZoom: number }
  | ({
      readonly type: 'tile';
      readonly id: number;
      readonly tile: TileCoord;
      readonly styleRevision: number;
    } & TileWorkerOutcome)
  | ({
      readonly type: 'terrain';
      readonly id: number;
      readonly tile: TileCoord;
    } & TerrainWorkerOutcome)
  | { readonly type: 'error'; readonly id: number; readonly message: string };
