// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

import {
  CameraFlightOptions,
  ImmersiveMapCameraController,
  ImmersiveMapCameraPosition,
  cameraPositionFromOption,
  normalizePadding,
  viewFromCameraPosition,
  type CameraCompletion,
  type ImmersiveMapCameraOption,
} from './camera.js';
import {
  ImmersiveMapEndureController,
  ImmersiveMapLayersController,
  ImmersiveMapPinsController,
  ImmersiveMapSceneModelsController,
} from './controllers.js';
import { ImmersiveMapSettings, type ImmersiveMapSettingsSource } from './settings.js';
import type {
  CameraBoundsInput,
  CameraFitBoundsOptions,
  EndureGpuStats,
  EndureStylePreset,
  FrameEvent,
  ImmersiveMapBackend,
  ImmersiveMapLayerTapEvent,
  ImmersiveMapLongPressEvent,
  ImmersiveMapPinTapEvent,
  ImmersiveMapSceneModelTapEvent,
  MapView,
  RenderDemandTier,
} from './types.js';
import {
  ensureWasmLoaded,
  parsePresetSentinel,
  resolveWasmUrl,
  type WasmMapEngine,
} from './wasmBridge.js';
import type { ExternalTerrainJob, ExternalTileJob } from './worker/protocol.js';
import {
  TileWorkerPool,
  defaultWorkerPoolSize,
  type TerrainJobResult,
  type TileJobResult,
} from './worker/pool.js';

export type { ImmersiveMapBackend } from './types.js';

const RAD_TO_DEG = 180 / Math.PI;

interface LoadedLabelAssets {
  readonly boldWebp: Uint8Array;
  readonly thinWebp: Uint8Array;
  readonly poiWebp: Uint8Array;
  readonly boldJson: string;
  readonly thinJson: string;
}

let treeModelAssetPromise: Promise<Uint8Array> | null = null;
let labelAssetsPromise: Promise<LoadedLabelAssets> | null = null;

async function fetchBytesAsset(url: URL): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch map asset ${url.pathname} (${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

async function fetchTextAsset(url: URL): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch map asset ${url.pathname} (${res.status})`);
  }
  return res.text();
}

function startTreeModelAssetFetch(): Promise<Uint8Array> {
  if (!treeModelAssetPromise) {
    // Literal URL required for Webpack 5 static asset emission.
    const url = new URL('./assets/tree_broadleaf.immtree', import.meta.url);
    treeModelAssetPromise = fetchBytesAsset(url).catch((err) => {
      treeModelAssetPromise = null;
      throw err;
    });
  }
  return treeModelAssetPromise;
}

function startLabelAssetsFetch(): Promise<LoadedLabelAssets> {
  if (!labelAssetsPromise) {
    // Literal URLs required for Webpack 5 static asset emission.
    const boldWebpUrl = new URL('./assets/atlas.webp', import.meta.url);
    const thinWebpUrl = new URL('./assets/atlas_thin.webp', import.meta.url);
    const poiWebpUrl = new URL('./assets/poi_sprites.webp', import.meta.url);
    const boldJsonUrl = new URL('./assets/atlas.json', import.meta.url);
    const thinJsonUrl = new URL('./assets/atlas_thin.json', import.meta.url);
    labelAssetsPromise = Promise.all([
      fetchBytesAsset(boldWebpUrl),
      fetchBytesAsset(thinWebpUrl),
      fetchBytesAsset(poiWebpUrl),
      fetchTextAsset(boldJsonUrl),
      fetchTextAsset(thinJsonUrl),
    ])
      .then(([boldWebp, thinWebp, poiWebp, boldJson, thinJson]) => ({
        boldWebp,
        thinWebp,
        poiWebp,
        boldJson,
        thinJson,
      }))
      .catch((err) => {
        labelAssetsPromise = null;
        throw err;
      });
  }
  return labelAssetsPromise;
}

/**
 * Parses the `?backend=webgl2|webgpu|auto` query parameter from `search`
 * (or `window.location.search` when omitted).
 */
export function parseBackendParam(search?: string): ImmersiveMapBackend | undefined {
  const query =
    search !== undefined
      ? search
      : typeof window !== 'undefined' && window.location
        ? window.location.search
        : '';
  if (!query) return undefined;
  try {
    const params = new URLSearchParams(query.startsWith('?') ? query.slice(1) : query);
    const raw = params.get('backend')?.trim().toLowerCase();
    if (raw === 'webgl2' || raw === 'webgpu' || raw === 'auto') {
      return raw;
    }
  } catch {
    // Ignore malformed query strings
  }
  return undefined;
}

export interface ImmersiveMapOptions {
  readonly container: HTMLElement;
  readonly settings: ImmersiveMapSettingsSource;
  readonly url?: string;
  readonly camera?: ImmersiveMapCameraOption;
  readonly cameraController?: ImmersiveMapCameraController;
  readonly workers?: number;
  readonly layers?: ImmersiveMapLayersController;
  readonly pins?: ImmersiveMapPinsController;
  readonly sceneModels?: ImmersiveMapSceneModelsController;
  readonly endure?: ImmersiveMapEndureController;
  readonly cameraControls?: boolean | { readonly isEnabled?: boolean; readonly maximumPitch?: number };
  readonly loadingIndicator?: boolean;
  readonly wasmUrl?: string | URL;
  readonly backend?: ImmersiveMapBackend;
}

interface ActivePointer {
  x: number;
  y: number;
  startX: number;
  startY: number;
  lastTime: number;
  vx: number;
  vy: number;
  button: number;
  pointerType: string;
  moved: boolean;
  longPressed: boolean;
  longPressTimer: ReturnType<typeof setTimeout> | null;
}

type PendingMaterialization =
  | { readonly kind: 'tile'; readonly result: TileJobResult }
  | { readonly kind: 'terrain'; readonly result: TerrainJobResult };

/**
 * Main-thread GPU materialization budget per rAF tick so burst worker completions
 * never spike a single frame past 16 ms.
 */
const MATERIALIZE_BUDGET_MS = 6.0;
const MAX_TILES_MATERIALIZED_PER_TICK = 3;
const MAX_TERRAIN_MATERIALIZED_PER_TICK = 2;

/** Target ambient idle frame rate (20 fps -> 50 ms interval). */
export const IDLE_AMBIENT_FPS = 20;
/** Minimum interval between ambient idle frames in milliseconds. */
export const IDLE_AMBIENT_INTERVAL_MS = 50;
/** Idle duration (ms) after which ambient rendering pauses completely to 0 fps. */
export const IDLE_PAUSE_AFTER_MS = 10_000;

export interface RenderDemandInputs {
  readonly cameraAnimating: boolean;
  readonly gestureActive: boolean;
  readonly avatarAnimating: boolean;
  readonly tilesLoading: boolean;
  readonly tilesFading: boolean;
  readonly hasAmbientEffects: boolean;
}

export interface RenderScheduleDecision {
  readonly tier: RenderDemandTier;
  readonly shouldRenderNow: boolean;
  readonly nextFrameDelayMs: number | null;
}

/**
 * 3-tier Render-on-Demand scheduler matching `map_render::RenderDemandPolicy`:
 * - `full`: only while camera is moving/animating, gestures are active, avatar is actively animating, or tiles are loading/fading.
 * - `ambient20fps`: idle < 10 s with ambient animated effects (water, clouds, wind, routes, location pulse) -> max 20 fps (50 ms interval).
 * - `paused`: idle >= 10 s OR `document.hidden` / `webglcontextlost` -> 0 GPU frames until activity or resume.
 */
export class WebRenderDemandPolicy {
  private lastActivityMs: number;
  private lastRenderedMs: number | null = null;
  private pausedExternal = false;
  private dirty = true;
  private currentTier: RenderDemandTier = 'full';

  constructor(nowMs: number) {
    this.lastActivityMs = nowMs;
  }

  get tier(): RenderDemandTier {
    return this.currentTier;
  }

  get isPaused(): boolean {
    return this.pausedExternal;
  }

  idleMs(nowMs: number): number {
    return Math.max(0, nowMs - this.lastActivityMs);
  }

  markActivity(nowMs: number): void {
    this.lastActivityMs = nowMs;
    this.dirty = true;
    if (!this.pausedExternal) {
      this.currentTier = 'full';
    }
  }

  setPaused(paused: boolean, nowMs: number): void {
    const wasPaused = this.pausedExternal;
    this.pausedExternal = paused;
    if (paused) {
      this.currentTier = 'paused';
    } else if (wasPaused) {
      this.lastActivityMs = nowMs;
      this.lastRenderedMs = null;
      this.dirty = true;
      this.currentTier = 'full';
    }
  }

  evaluate(nowMs: number, inputs: RenderDemandInputs): RenderScheduleDecision {
    if (this.pausedExternal) {
      this.currentTier = 'paused';
      return { tier: 'paused', shouldRenderNow: false, nextFrameDelayMs: null };
    }

    const fullWork =
      inputs.cameraAnimating ||
      inputs.gestureActive ||
      inputs.avatarAnimating ||
      inputs.tilesLoading ||
      inputs.tilesFading;

    if (fullWork || this.dirty) {
      this.lastActivityMs = nowMs;
      this.lastRenderedMs = nowMs;
      this.dirty = false;
      this.currentTier = 'full';
      const nextFrameDelayMs = fullWork
        ? 0
        : inputs.hasAmbientEffects
          ? IDLE_AMBIENT_INTERVAL_MS
          : null;
      return { tier: 'full', shouldRenderNow: true, nextFrameDelayMs };
    }

    const idle = Math.max(0, nowMs - this.lastActivityMs);
    if (idle + 1e-3 >= IDLE_PAUSE_AFTER_MS || !inputs.hasAmbientEffects) {
      this.currentTier = 'paused';
      return { tier: 'paused', shouldRenderNow: false, nextFrameDelayMs: null };
    }

    this.currentTier = 'ambient20fps';
    const shouldRenderNow =
      this.lastRenderedMs === null || nowMs - this.lastRenderedMs + 1e-3 >= IDLE_AMBIENT_INTERVAL_MS;

    if (shouldRenderNow) {
      this.lastRenderedMs = nowMs;
      const nextIdle = nowMs + IDLE_AMBIENT_INTERVAL_MS - this.lastActivityMs;
      const nextFrameDelayMs =
        nextIdle + 1e-3 >= IDLE_PAUSE_AFTER_MS ? null : IDLE_AMBIENT_INTERVAL_MS;
      return { tier: 'ambient20fps', shouldRenderNow: true, nextFrameDelayMs };
    }

    const elapsed = nowMs - (this.lastRenderedMs ?? nowMs);
    const remaining = Math.min(
      IDLE_AMBIENT_INTERVAL_MS,
      Math.max(1, Math.ceil(IDLE_AMBIENT_INTERVAL_MS - elapsed)),
    );
    return { tier: 'ambient20fps', shouldRenderNow: false, nextFrameDelayMs: remaining };
  }

  scheduleAfterRender(nowMs: number, inputs: RenderDemandInputs): RenderScheduleDecision {
    this.lastRenderedMs = nowMs;
    this.dirty = false;

    if (this.pausedExternal) {
      this.currentTier = 'paused';
      return { tier: 'paused', shouldRenderNow: false, nextFrameDelayMs: null };
    }

    const fullWork =
      inputs.cameraAnimating ||
      inputs.gestureActive ||
      inputs.avatarAnimating ||
      inputs.tilesLoading ||
      inputs.tilesFading;

    if (fullWork) {
      this.lastActivityMs = nowMs;
      this.currentTier = 'full';
      return { tier: 'full', shouldRenderNow: true, nextFrameDelayMs: 0 };
    }

    const idle = Math.max(0, nowMs - this.lastActivityMs);
    if (!inputs.hasAmbientEffects || idle + IDLE_AMBIENT_INTERVAL_MS + 1e-3 > IDLE_PAUSE_AFTER_MS) {
      this.currentTier = 'paused';
      return { tier: 'paused', shouldRenderNow: false, nextFrameDelayMs: null };
    }

    this.currentTier = 'ambient20fps';
    return {
      tier: 'ambient20fps',
      shouldRenderNow: false,
      nextFrameDelayMs: IDLE_AMBIENT_INTERVAL_MS,
    };
  }
}

function isDocumentHidden(): boolean {
  return typeof document !== 'undefined' && Boolean(document.hidden);
}

/**
 * Drop-in `ImmersiveMap` backed by `ImmersiveMapCore`'s unified Rust `map-render`
 * engine compiled to WebAssembly with automatic WebGPU -> WebGL2 fallback.
 */
export class ImmersiveMap {
  readonly canvas: HTMLCanvasElement;
  readonly camera: ImmersiveMapCameraController;
  readonly pins: ImmersiveMapPinsController;
  readonly layers: ImmersiveMapLayersController;
  readonly sceneModels: ImmersiveMapSceneModelsController;
  readonly endure: ImmersiveMapEndureController;
  readonly ready: Promise<void>;

  private readonly container: HTMLElement;
  private engine: WasmMapEngine | null;
  private workerPool: TileWorkerPool | null = null;
  private lastSyncedConfigRevision = -1;
  private loadedLabelJson: { readonly boldJson: string; readonly thinJson: string } | null = null;
  private readonly pendingMaterializations: PendingMaterialization[] = [];
  private inFlightWorkerJobs = 0;
  private currentSettings: ImmersiveMapSettings;
  private dpr: number;
  private cssWidth: number;
  private cssHeight: number;
  private frameNumber = 0;
  private lastFrameSec = 0;
  private lastReliefRevision = 0;
  private rafId: number | null = null;
  private ambientTimerId: ReturnType<typeof setTimeout> | null = null;
  private readonly renderPolicy: WebRenderDemandPolicy;
  private contextLost = false;
  private dirty = false;
  private destroyed = false;
  private activeFlightCompletion: CameraCompletion | null = null;
  private flightActive = false;

  private readonly frameListeners = new Set<(event: FrameEvent) => void>();
  private readonly reliefLoadedListeners = new Set<() => void>();
  private readonly pinTapListeners = new Set<(event: ImmersiveMapPinTapEvent) => void>();
  private readonly layerTapListeners = new Set<(event: ImmersiveMapLayerTapEvent) => void>();
  private readonly sceneModelTapListeners = new Set<(event: ImmersiveMapSceneModelTapEvent) => void>();
  private readonly longPressListeners = new Set<(event: ImmersiveMapLongPressEvent) => void>();
  private readonly contextLostListeners = new Set<(event: Event) => void>();
  private readonly contextRestoredListeners = new Set<(event: Event) => void>();

  private resizeObserver: ResizeObserver | null = null;
  private readonly cleanupDomListeners: Array<() => void> = [];
  private readonly activePointers = new Map<number, ActivePointer>();
  private prevPinchDist = 0;
  private prevPinchAngle = 0;
  private prevPinchCenterX = 0;
  private prevPinchCenterY = 0;

  static async create(options: ImmersiveMapOptions): Promise<ImmersiveMap> {
    // Kick off parallel external asset fetches immediately alongside WASM instantiation
    // without blocking engine creation or the first 2D frame.
    const treeFetch = startTreeModelAssetFetch();
    const labelsFetch = startLabelAssetsFetch();

    const wasm = await ensureWasmLoaded(options.wasmUrl);
    const settings = ImmersiveMapSettings.of(options.settings);

    const canvas = document.createElement('canvas');
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    canvas.style.touchAction = 'none';
    options.container.appendChild(canvas);

    const rect = options.container.getBoundingClientRect();
    const cssW = Math.max(1, Math.round(options.container.clientWidth || rect.width || 800));
    const cssH = Math.max(1, Math.round(options.container.clientHeight || rect.height || 600));
    const dpr = Math.max(1, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
    const deviceW = Math.max(1, Math.round(cssW * dpr));
    const deviceH = Math.max(1, Math.round(cssH * dpr));
    canvas.width = deviceW;
    canvas.height = deviceH;

    let styleBytes = settings.data.styleBytes;
    const preset = settings.data.stylePreset ?? parsePresetSentinel(styleBytes);
    if (preset) {
      styleBytes = wasm.endure_style_bytes(preset);
    }

    const tileTemplate = settings.data.tiles.network.tileURLTemplate || '';
    const maxZoom = settings.data.tiles.network.tileURLMaximumZoom ?? 15;
    const resolvedBackend = options.backend ?? parseBackendParam();
    const forcedBackend =
      resolvedBackend === 'webgpu' || resolvedBackend === 'webgl2' ? resolvedBackend : undefined;

    const engine = await wasm.MapWebEngine.create(
      canvas,
      deviceW,
      deviceH,
      dpr,
      styleBytes,
      tileTemplate,
      maxZoom,
      forcedBackend,
    );

    const wasmUrl = String(resolveWasmUrl(options.wasmUrl));
    const instance = new ImmersiveMap(
      options,
      canvas,
      engine,
      settings,
      cssW,
      cssH,
      dpr,
      wasmUrl,
    );

    // Hot-load external tree model and label atlases asynchronously as they arrive.
    void treeFetch
      .then((treeBytes) => {
        instance.applyTreeModelAsset(treeBytes);
      })
      .catch((err) => {
        console.warn('[map-web] external tree model load failed:', err);
      });
    void labelsFetch
      .then((assets) => {
        instance.applyLabelAssets(assets);
      })
      .catch((err) => {
        console.warn('[map-web] external label assets load failed:', err);
      });

    return instance;
  }

  private constructor(
    options: ImmersiveMapOptions,
    canvas: HTMLCanvasElement,
    engine: WasmMapEngine,
    settings: ImmersiveMapSettings,
    cssW: number,
    cssH: number,
    dpr: number,
    wasmUrl: string,
  ) {
    this.container = options.container;
    this.canvas = canvas;
    this.engine = engine;
    this.currentSettings = settings;
    this.cssWidth = cssW;
    this.cssHeight = cssH;
    this.dpr = dpr;
    this.ready = Promise.resolve();

    this.camera = options.cameraController ?? new ImmersiveMapCameraController();
    this.pins = options.pins ?? new ImmersiveMapPinsController();
    this.layers = options.layers ?? new ImmersiveMapLayersController();
    this.sceneModels = options.sceneModels ?? new ImmersiveMapSceneModelsController();
    this.endure = options.endure ?? new ImmersiveMapEndureController();

    this.applySettingsToEngine(settings, null);
    this.initWorkerPool(options.workers, wasmUrl, settings.data.tiles.network.headers);

    const conn =
      typeof navigator !== 'undefined'
        ? (navigator as { connection?: { saveData?: boolean; addEventListener?: (e: string, cb: () => void) => void; removeEventListener?: (e: string, cb: () => void) => void } }).connection
        : undefined;
    if (conn) {
      const syncSaveData = () => {
        this.engine?.set_save_data?.(Boolean(conn.saveData));
      };
      syncSaveData();
      if (typeof conn.addEventListener === 'function') {
        conn.addEventListener('change', syncSaveData);
        this.cleanupDomListeners.push(() => conn.removeEventListener?.('change', syncSaveData));
      }
    }

    if (options.camera) {
      const pos = cameraPositionFromOption(options.camera);
      this.engine.set_camera_position(
        pos.latitudeDegrees,
        pos.longitudeDegrees,
        pos.zoom,
        pos.bearing,
        pos.pitch,
      );
      this.camera._notifyPosition(pos, false);
    } else {
      this.syncCameraSnapshot(false);
    }

    const initNowMs = performance.now();
    this.renderPolicy = new WebRenderDemandPolicy(initNowMs);
    this.lastFrameSec = initNowMs / 1000;
    this.lastReliefRevision = this.engine.relief_revision();

    this.attachControllers();
    this.attachResizeObserver();
    this.attachGestures();
    this.attachLifecycleListeners();
    if (!isDocumentHidden()) {
      this.requestFrame();
    } else {
      this.renderPolicy.setPaused(true, initNowMs);
    }
  }

  /** Active GPU backend (`"webgpu"` or `"webgl2"`). */
  get backendName(): string {
    return this.engine?.backend_name() ?? 'destroyed';
  }

  /** Total GPU frames rendered by this map instance. */
  get frameCount(): number {
    return this.engine?.frame_count?.() ?? this.frameNumber;
  }

  /** Current 3-tier render-on-demand state (`'full'`, `'ambient20fps'`, or `'paused'`). */
  get renderTier(): RenderDemandTier {
    return this.renderPolicy.tier;
  }

  /** Whether the underlying WebGL2 context is currently lost. */
  get isContextLost(): boolean {
    return this.contextLost;
  }

  /** Live GPU memory, buffer, texture, tile, and frame counters. */
  getGpuStats(): EndureGpuStats {
    return this.endure.getGpuStats();
  }

  get settings(): ImmersiveMapSettings {
    return this.currentSettings;
  }

  set settings(next: ImmersiveMapSettings) {
    void this.setSettings(next);
  }

  async setSettings(
    nextOrUpdater:
      | ImmersiveMapSettingsSource
      | ((current: ImmersiveMapSettings) => ImmersiveMapSettings),
  ): Promise<void> {
    if (this.destroyed || !this.engine) return;
    const prev = this.currentSettings;
    const next =
      typeof nextOrUpdater === 'function'
        ? nextOrUpdater(prev)
        : ImmersiveMapSettings.of(nextOrUpdater);
    this.currentSettings = next;
    this.applySettingsToEngine(next, prev);
    this.requestFrame();
  }

  get view(): MapView {
    if (!this.engine) return viewFromCameraPosition(ImmersiveMapCameraPosition.default);
    const s = this.engine.camera_state();
    return {
      center: [s[1], s[0]],
      zoom: s[2],
      bearing: s[3] * RAD_TO_DEG,
      pitch: s[4] * RAD_TO_DEG,
    };
  }

  set view(partial: Partial<MapView>) {
    if (!this.engine) return;
    const cur = this.readCameraPosition();
    const next = cameraPositionFromOption(partial, cur);
    this.camera.jump(next);
  }

  elevation(longitude: number, latitude: number): number | undefined {
    return this.engine?.elevation(longitude, latitude);
  }

  onFrame(listener: (event: FrameEvent) => void): () => void {
    this.frameListeners.add(listener);
    return () => {
      this.frameListeners.delete(listener);
    };
  }

  onReliefLoaded(listener: () => void): () => void {
    this.reliefLoadedListeners.add(listener);
    return () => {
      this.reliefLoadedListeners.delete(listener);
    };
  }

  onPinTap(listener: (event: ImmersiveMapPinTapEvent) => void): () => void {
    this.pinTapListeners.add(listener);
    return () => {
      this.pinTapListeners.delete(listener);
    };
  }

  onLayerTap(listener: (event: ImmersiveMapLayerTapEvent) => void): () => void {
    this.layerTapListeners.add(listener);
    return () => {
      this.layerTapListeners.delete(listener);
    };
  }

  onSceneModelTap(listener: (event: ImmersiveMapSceneModelTapEvent) => void): () => void {
    this.sceneModelTapListeners.add(listener);
    return () => {
      this.sceneModelTapListeners.delete(listener);
    };
  }

  onLongPress(listener: (event: ImmersiveMapLongPressEvent) => void): () => void {
    this.longPressListeners.add(listener);
    return () => {
      this.longPressListeners.delete(listener);
    };
  }

  /** Subscribes to WebGL2 `webglcontextlost` events on the map canvas. */
  onContextLost(listener: (event: Event) => void): () => void {
    this.contextLostListeners.add(listener);
    return () => {
      this.contextLostListeners.delete(listener);
    };
  }

  /** Subscribes to WebGL2 `webglcontextrestored` events on the map canvas. */
  onContextRestored(listener: (event: Event) => void): () => void {
    this.contextRestoredListeners.add(listener);
    return () => {
      this.contextRestoredListeners.delete(listener);
    };
  }

  projectCoordinate(coord: {
    readonly lng: number;
    readonly lat: number;
  }): { readonly x: number; readonly y: number } | null {
    if (!this.engine) return null;
    const pt = this.engine.project(coord.lng, coord.lat);
    if (!pt || pt.length < 2) return null;
    return { x: pt[0] / this.dpr, y: pt[1] / this.dpr };
  }

  projectCoordinateAtAltitude(
    coord: {
      readonly lng: number;
      readonly lat: number;
    },
    altitudeMeters: number,
  ): { readonly x: number; readonly y: number } | null {
    if (!this.engine) return null;
    const pt = this.engine.project_at_altitude(coord.lng, coord.lat, altitudeMeters);
    if (!pt || pt.length < 2) return null;
    return { x: pt[0] / this.dpr, y: pt[1] / this.dpr };
  }

  unprojectPoint(point: {
    readonly x: number;
    readonly y: number;
  }): { readonly lng: number; readonly lat: number } | null {
    if (!this.engine) return null;
    const geo = this.engine.unproject(point.x * this.dpr, point.y * this.dpr);
    if (!geo || geo.length < 2) return null;
    return { lng: geo[0], lat: geo[1] };
  }

  private cancelScheduledTicks(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.ambientTimerId !== null) {
      clearTimeout(this.ambientTimerId);
      this.ambientTimerId = null;
    }
  }

  private scheduleAmbientTick(delayMs: number): void {
    if (this.destroyed || !this.engine || this.contextLost || isDocumentHidden()) return;
    if (this.rafId !== null || this.ambientTimerId !== null) return;
    this.ambientTimerId = setTimeout(() => {
      this.ambientTimerId = null;
      if (this.destroyed || !this.engine || this.contextLost || isDocumentHidden()) return;
      if (this.rafId === null) {
        this.rafId = requestAnimationFrame(this.tick);
      }
    }, Math.max(1, Math.round(delayMs)));
  }

  requestFrame(): void {
    if (this.destroyed || !this.engine) return;
    const nowMs = performance.now();
    this.renderPolicy.markActivity(nowMs);
    this.dirty = true;
    if (this.contextLost || isDocumentHidden()) {
      this.cancelScheduledTicks();
      return;
    }
    if (this.ambientTimerId !== null) {
      clearTimeout(this.ambientTimerId);
      this.ambientTimerId = null;
    }
    if (this.rafId === null) {
      this.rafId = requestAnimationFrame(this.tick);
    }
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.cancelScheduledTicks();
    this.resolveFlightCompletion(false);
    for (const p of this.activePointers.values()) {
      if (p.longPressTimer !== null) clearTimeout(p.longPressTimer);
    }
    this.activePointers.clear();
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    for (const fn of this.cleanupDomListeners) fn();
    this.cleanupDomListeners.length = 0;

    this.camera._attachHost(null, null);
    this.pins._attachSync(null);
    this.layers._attachEngine(null, null);
    this.sceneModels._attachEngine(null, null);
    this.endure.destroy();

    this.frameListeners.clear();
    this.reliefLoadedListeners.clear();
    this.pinTapListeners.clear();
    this.layerTapListeners.clear();
    this.sceneModelTapListeners.clear();
    this.longPressListeners.clear();
    this.contextLostListeners.clear();
    this.contextRestoredListeners.clear();

    this.workerPool?.dispose();
    this.workerPool = null;
    this.pendingMaterializations.length = 0;

    const eng = this.engine;
    this.engine = null;
    if (eng) {
      eng.destroy();
      eng.free?.();
    }
    if (this.canvas.parentElement === this.container) {
      this.container.removeChild(this.canvas);
    }
  }

  // ── Internal: Settings Application ────────────────────────────────────────

  private applySettingsToEngine(
    next: ImmersiveMapSettings,
    prev: ImmersiveMapSettings | null,
  ): void {
    const engine = this.engine;
    if (!engine) return;

    // 1. Style / preset hot-swap (only when style changed on subsequent calls)
    if (prev !== null) {
      if (next.data.stylePreset && next.data.stylePreset !== prev.data.stylePreset) {
        engine.set_endure_style_preset(next.data.stylePreset);
      } else if (next.data.styleBytes !== prev.data.styleBytes) {
        engine.set_style_bytes(next.data.styleBytes);
      }
    }

    // 2. Vector tiles
    const net = next.data.tiles.network;
    const prevNet = prev?.data.tiles.network;
    if (
      prev !== null &&
      net.tileURLTemplate &&
      (net.tileURLTemplate !== prevNet?.tileURLTemplate ||
        net.tileURLMaximumZoom !== prevNet?.tileURLMaximumZoom)
    ) {
      engine.set_tile_addresses(net.tileURLTemplate, net.tileURLMaximumZoom);
    }

    // 3. Terrain source & ground relief
    const gr = next.data.tiles.groundRelief;
    const prevGr = prev?.data.tiles.groundRelief;
    if (
      gr.source.tileURLTemplate &&
      (prev === null ||
        gr.source.tileURLTemplate !== prevGr?.source.tileURLTemplate ||
        gr.source.encoding !== prevGr?.source.encoding ||
        gr.displacementMaximumZoom !== prevGr?.displacementMaximumZoom)
    ) {
      if (gr.isEnabled) {
        engine.set_terrain_source(
          gr.source.tileURLTemplate,
          gr.displacementMaximumZoom,
          gr.source.encoding,
        );
      }
    }
    if (
      prev === null ||
      gr.isEnabled !== prevGr?.isEnabled ||
      gr.exaggeration !== prevGr?.exaggeration
    ) {
      engine.set_ground_relief(gr.isEnabled, gr.exaggeration);
    }

    // 4. Model archive & dedicated distant landmark horizon archive
    const ma = next.data.modelArchive.archiveURL;
    if (prev === null || ma !== prev.data.modelArchive.archiveURL) {
      engine.set_model_archive(ma ?? undefined);
    }
    const la = next.data.landmarkArchive.archiveURL;
    if (prev === null || la !== prev.data.landmarkArchive.archiveURL) {
      engine.set_landmark_archive(la ?? undefined);
    }

    // 5. Globe presentation
    if (prev === null || next.data.presentation.isGlobeEnabled !== prev.data.presentation.isGlobeEnabled) {
      engine.set_globe_enabled(next.data.presentation.isGlobeEnabled);
    }

    // 6. Labels, shadows, building extrusion
    if (prev === null || next.data.labels.isEnabled !== prev.data.labels.isEnabled) {
      engine.set_labels_enabled(next.data.labels.isEnabled);
    }
    if (prev === null || next.data.scene.shadows.isEnabled !== prev.data.scene.shadows.isEnabled) {
      engine.set_shadows_enabled(next.data.scene.shadows.isEnabled);
    }
    if (
      prev === null ||
      next.data.scene.extrusion.buildingsMinimumZoom !==
        prev.data.scene.extrusion.buildingsMinimumZoom
    ) {
      engine.set_buildings_minimum_zoom(next.data.scene.extrusion.buildingsMinimumZoom);
    }

    this.syncWorkerStyleIfNeeded();
  }

  // ── Internal: Web Worker Pool & Time-Sliced Materialization ───────────────

  private initWorkerPool(
    requestedWorkers: number | undefined,
    wasmUrl: string,
    requestHeaders?: Readonly<Record<string, string>>,
  ): void {
    if (!this.engine || typeof Worker === 'undefined') return;
    const size = defaultWorkerPoolSize(requestedWorkers);
    if (size <= 0) return;

    try {
      const configJson = this.engine.export_parse_config_json();
      const pool = new TileWorkerPool({
        size,
        wasmUrl,
        configJson,
        boldJson: this.loadedLabelJson?.boldJson,
        thinJson: this.loadedLabelJson?.thinJson,
        requestHeaders,
      });
      pool.onArchiveDepth = (maxZoom) => {
        if (this.destroyed || !this.engine) return;
        this.engine.set_remote_archive_max_zoom(maxZoom);
        this.syncWorkerStyleIfNeeded();
      };
      this.workerPool = pool;
      this.lastSyncedConfigRevision = this.engine.parse_config_revision();
      this.engine.set_external_workers(true);
      void pool.ready.catch((err) => {
        if (this.destroyed || this.workerPool !== pool) return;
        console.warn('[map-web] TileWorkerPool failed to initialize; falling back to single-thread loader:', err);
        pool.dispose();
        this.workerPool = null;
        this.pendingMaterializations.length = 0;
        this.engine?.set_external_workers(false);
        this.requestFrame();
      });
    } catch (err) {
      console.warn('[map-web] Failed to start TileWorkerPool; falling back to single-thread loader:', err);
      this.workerPool = null;
      this.engine.set_external_workers(false);
    }
  }

  private syncWorkerStyleIfNeeded(force = false): void {
    if (!this.workerPool || !this.engine) return;
    const rev = this.engine.parse_config_revision();
    if (!force && rev === this.lastSyncedConfigRevision) return;
    this.lastSyncedConfigRevision = rev;
    try {
      const configJson = this.engine.export_parse_config_json();
      this.workerPool.updateStyle(
        configJson,
        force ? this.loadedLabelJson?.boldJson : undefined,
        force ? this.loadedLabelJson?.thinJson : undefined,
      );
    } catch (err) {
      console.warn('[map-web] syncWorkerStyleIfNeeded failed:', err);
    }
  }

  private flushMaterializations(): void {
    const engine = this.engine;
    if (!engine || this.pendingMaterializations.length === 0) return;
    const startMs = performance.now();
    let tilesDone = 0;
    let terrainDone = 0;
    let processed = 0;

    while (this.pendingMaterializations.length > 0) {
      if (processed > 0 && performance.now() - startMs >= MATERIALIZE_BUDGET_MS) {
        break;
      }
      const next = this.pendingMaterializations[0];
      if (next.kind === 'tile' && tilesDone >= MAX_TILES_MATERIALIZED_PER_TICK) {
        break;
      }
      if (next.kind === 'terrain' && terrainDone >= MAX_TERRAIN_MATERIALIZED_PER_TICK) {
        break;
      }
      this.pendingMaterializations.shift();
      processed += 1;

      if (next.kind === 'tile') {
        tilesDone += 1;
        const { tile, styleRevision, outcome } = next.result;
        try {
          if (outcome.outcome === 'ready') {
            engine.submit_prepared_tile(
              tile.z,
              tile.x,
              tile.y,
              styleRevision,
              new Uint8Array(outcome.prepared),
              outcome.parseMs / 1000,
            );
          } else if (outcome.outcome === 'missing') {
            engine.submit_missing_tile(tile.z, tile.x, tile.y, styleRevision);
          } else {
            engine.submit_failed_tile(tile.z, tile.x, tile.y, styleRevision, outcome.message);
          }
        } catch (err) {
          engine.submit_failed_tile(tile.z, tile.x, tile.y, styleRevision, String(err));
        }
      } else {
        terrainDone += 1;
        const { tile, outcome } = next.result;
        try {
          if (outcome.outcome === 'ready') {
            engine.submit_decoded_terrain(tile.z, tile.x, tile.y, new Uint8Array(outcome.terrain));
          } else if (outcome.outcome === 'missing') {
            engine.submit_missing_terrain(tile.z, tile.x, tile.y);
          } else {
            engine.submit_failed_terrain(tile.z, tile.x, tile.y, outcome.message);
          }
        } catch (err) {
          engine.submit_failed_terrain(tile.z, tile.x, tile.y, String(err));
        }
      }
    }
  }

  private pumpWorkerJobs(): void {
    const engine = this.engine;
    const pool = this.workerPool;
    if (!engine || !pool || this.destroyed) return;

    this.syncWorkerStyleIfNeeded();

    const maxTileBatch = Math.max(4, pool.workerCount * 4);
    const tileJobsJson = engine.drain_pending_tile_jobs_json(maxTileBatch);
    if (tileJobsJson !== '[]') {
      const tileJobs = JSON.parse(tileJobsJson) as ExternalTileJob[];
      for (const job of tileJobs) {
        this.inFlightWorkerJobs += 1;
        pool
          .loadTile(job)
          .then(
            (result) => {
              this.inFlightWorkerJobs = Math.max(0, this.inFlightWorkerJobs - 1);
              if (this.destroyed || !this.engine) return;
              this.pendingMaterializations.push({ kind: 'tile', result });
              this.requestFrame();
            },
            (err: unknown) => {
              this.inFlightWorkerJobs = Math.max(0, this.inFlightWorkerJobs - 1);
              if (this.destroyed || !this.engine) return;
              this.pendingMaterializations.push({
                kind: 'tile',
                result: {
                  tile: { z: job.z, x: job.x, y: job.y },
                  styleRevision: job.styleRevision,
                  outcome: { outcome: 'failed', message: String(err) },
                },
              });
              this.requestFrame();
            },
          );
      }
    }

    const maxTerrainBatch = Math.max(4, pool.workerCount * 2);
    const terrainJobsJson = engine.drain_pending_terrain_jobs_json(maxTerrainBatch);
    if (terrainJobsJson !== '[]') {
      const terrainJobs = JSON.parse(terrainJobsJson) as ExternalTerrainJob[];
      for (const job of terrainJobs) {
        this.inFlightWorkerJobs += 1;
        pool
          .loadTerrain(job)
          .then(
            (result) => {
              this.inFlightWorkerJobs = Math.max(0, this.inFlightWorkerJobs - 1);
              if (this.destroyed || !this.engine) return;
              this.pendingMaterializations.push({ kind: 'terrain', result });
              this.requestFrame();
            },
            (err: unknown) => {
              this.inFlightWorkerJobs = Math.max(0, this.inFlightWorkerJobs - 1);
              if (this.destroyed || !this.engine) return;
              this.pendingMaterializations.push({
                kind: 'terrain',
                result: {
                  tile: { z: job.z, x: job.x, y: job.y },
                  outcome: { outcome: 'failed', message: String(err) },
                },
              });
              this.requestFrame();
            },
          );
      }
    }
  }

  private applyTreeModelAsset(bytes: Uint8Array): void {
    if (this.destroyed || !this.engine) return;
    try {
      this.engine.set_tree_model(bytes);
      this.syncWorkerStyleIfNeeded();
      this.requestFrame();
    } catch (err) {
      console.warn('[map-web] set_tree_model failed:', err);
    }
  }

  private applyLabelAssets(assets: LoadedLabelAssets): void {
    if (this.destroyed || !this.engine) return;
    try {
      this.engine.set_label_assets(
        assets.boldWebp,
        assets.thinWebp,
        assets.poiWebp,
        assets.boldJson,
        assets.thinJson,
      );
      this.loadedLabelJson = { boldJson: assets.boldJson, thinJson: assets.thinJson };
      this.syncWorkerStyleIfNeeded(true);
      this.requestFrame();
    } catch (err) {
      console.warn('[map-web] set_label_assets failed:', err);
    }
  }

  // ── Internal: Controllers & Render Loop ───────────────────────────────────

  private attachControllers(): void {
    const req = () => this.requestFrame();
    this.camera._attachHost(
      {
        jump: (position, options) => {
          if (!this.engine) return;
          if (options.yieldsToGestures && this.activePointers.size > 0) return;
          this.resolveFlightCompletion(false);
          this.engine.set_camera_position(
            position.latitudeDegrees,
            position.longitudeDegrees,
            position.zoom,
            position.bearing,
            position.pitch,
          );
          this.syncCameraSnapshot(false);
          this.requestFrame();
        },
        fly: (position, options, completion) => {
          if (!this.engine) {
            completion?.(false);
            return;
          }
          this.resolveFlightCompletion(false);
          const dur = options?.duration ?? CameraFlightOptions.default.duration;
          const started = this.engine.fly_to(
            position.latitudeDegrees,
            position.longitudeDegrees,
            position.zoom,
            position.bearing,
            position.pitch,
            dur,
          );
          if (dur <= 0 || !started) {
            this.syncCameraSnapshot(false);
            this.requestFrame();
            completion?.(true);
            return;
          }
          this.activeFlightCompletion = completion;
          this.flightActive = true;
          this.requestFrame();
        },
        cancelFlight: () => {
          this.engine?.cancel_animations();
          this.resolveFlightCompletion(false);
        },
        fitBounds: (
          bounds: CameraBoundsInput,
          options: CameraFitBoundsOptions,
          completion: CameraCompletion | null,
        ) => {
          if (!this.engine) {
            completion?.(false);
            return;
          }
          this.resolveFlightCompletion(false);
          const pad = normalizePadding(options.padding);
          const maxZoom = options.maxZoom ?? 18;
          const dur = options.duration ?? 0.75;
          this.engine.fit_bounds(
            bounds.south,
            bounds.west,
            bounds.north,
            bounds.east,
            pad.top,
            pad.left,
            pad.bottom,
            pad.right,
            maxZoom,
            dur,
          );
          if (dur <= 0) {
            this.syncCameraSnapshot(false);
            this.requestFrame();
            completion?.(true);
          } else {
            this.activeFlightCompletion = completion;
            this.flightActive = true;
            this.requestFrame();
          }
        },
        getView: () => this.view,
      },
      {
        project: (coord) => this.projectCoordinate(coord),
        projectAtAltitude: (coord, altitudeMeters) =>
          this.projectCoordinateAtAltitude(coord, altitudeMeters),
        unproject: (pt) => this.unprojectPoint(pt),
      },
    );

    this.pins._attachSync((pins) => {
      if (!this.engine) return;
      this.engine.set_pins_2d_json(ImmersiveMapPinsController.serializePins2D(pins));
      this.requestFrame();
    });

    this.layers._attachEngine(this.engine, req);
    this.sceneModels._attachEngine(this.engine, req);
    this.endure._attachHost(
      this.engine,
      () => this.dpr,
      req,
      async (preset: EndureStylePreset) => {
        if (!this.engine) return;
        this.engine.set_endure_style_preset(preset);
        this.syncWorkerStyleIfNeeded();
        this.requestFrame();
      },
    );
  }

  private resolveFlightCompletion(finished: boolean): void {
    const cb = this.activeFlightCompletion;
    this.activeFlightCompletion = null;
    this.flightActive = false;
    if (cb) {
      queueMicrotask(() => cb(finished));
    }
  }

  private readCameraPosition(): ImmersiveMapCameraPosition {
    if (!this.engine) return ImmersiveMapCameraPosition.default;
    const s = this.engine.camera_state();
    return ImmersiveMapCameraPosition.make(s[0], s[1], s[2], s[3], s[4]);
  }

  private syncCameraSnapshot(isSpherical: boolean): void {
    this.camera._notifyPosition(this.readCameraPosition(), isSpherical);
  }

  private readonly tick = (nowMs: number): void => {
    this.rafId = null;
    if (this.destroyed || !this.engine) return;
    if (this.contextLost || isDocumentHidden()) {
      this.renderPolicy.setPaused(true, nowMs);
      this.cancelScheduledTicks();
      return;
    }

    const nowSec = nowMs / 1000;
    const dtSec = Math.min(0.1, Math.max(0.001, nowSec - this.lastFrameSec));
    this.lastFrameSec = nowSec;
    this.dirty = false;

    this.endure._fireBeforeFrame(dtSec, nowSec);

    const animating = this.engine.advance_animations(nowSec);
    if (this.flightActive && !animating) {
      this.resolveFlightCompletion(true);
    }

    this.flushMaterializations();

    const stats = this.engine.render();
    this.frameNumber = stats.frameCount ?? this.frameNumber + 1;

    this.pumpWorkerJobs();

    this.syncCameraSnapshot(stats.spherical);

    if (stats.reliefRevision !== this.lastReliefRevision) {
      this.lastReliefRevision = stats.reliefRevision;
      for (const cb of this.reliefLoadedListeners) cb();
    }

    this.endure._pollReplacedBuildingIds();

    if (this.frameListeners.size > 0) {
      const ev: FrameEvent = {
        frameNumber: this.frameNumber,
        cpuMilliseconds: stats.frameMs,
        gpuMilliseconds: undefined,
        draws: stats.drawnTiles,
        visibleTiles: stats.visibleTiles,
        renderedTiles: stats.drawnTiles,
        loadingTiles: stats.isLoading ? 1 : 0,
        pendingTerrainTiles: 0,
        pendingLayerMeshes: 0,
        pendingSceneModelMeshes: 0,
        drawnAppLayers: this.layers.layers.length,
        drawnTileGridTiles: 0,
        transition: stats.spherical ? 0 : 1,
        hasPendingWork: stats.isLoading,
        backend: stats.backend,
      };
      for (const cb of this.frameListeners) cb(ev);
    }

    if (this.dirty) {
      this.renderPolicy.markActivity(nowMs);
      this.rafId = requestAnimationFrame(this.tick);
      return;
    }

    const decision = this.renderPolicy.scheduleAfterRender(nowMs, {
      cameraAnimating: animating || this.flightActive,
      gestureActive: this.activePointers.size > 0,
      avatarAnimating: this.endure.isContinuousRenderingRequested,
      tilesLoading:
        stats.isLoading ||
        this.pendingMaterializations.length > 0 ||
        this.inFlightWorkerJobs > 0,
      tilesFading: stats.isFading,
      hasAmbientEffects: stats.hasAmbientAnimation ?? this.endure.hasAmbientAnimation,
    });

    if (decision.nextFrameDelayMs === 0) {
      this.rafId = requestAnimationFrame(this.tick);
    } else if (decision.nextFrameDelayMs !== null) {
      this.scheduleAmbientTick(decision.nextFrameDelayMs);
    }
  };

  // ── Internal: Visibility & WebGL2 Context Loss Recovery ───────────────────

  private attachLifecycleListeners(): void {
    const onVisibilityChange = () => {
      if (this.destroyed) return;
      const nowMs = performance.now();
      const hidden = isDocumentHidden();
      if (hidden) {
        this.renderPolicy.setPaused(true, nowMs);
        this.cancelScheduledTicks();
      } else if (!this.contextLost) {
        this.renderPolicy.setPaused(false, nowMs);
        this.requestFrame();
      }
    };

    const onContextLost = (event: Event) => {
      event.preventDefault();
      if (this.destroyed) return;
      this.contextLost = true;
      this.renderPolicy.setPaused(true, performance.now());
      this.cancelScheduledTicks();
      for (const cb of this.contextLostListeners) cb(event);
      this.endure._fireContextLost(event);
    };

    const onContextRestored = (event: Event) => {
      if (this.destroyed) return;
      this.contextLost = false;
      const nowMs = performance.now();
      const hidden = isDocumentHidden();
      this.renderPolicy.setPaused(hidden, nowMs);
      for (const cb of this.contextRestoredListeners) cb(event);
      this.endure._fireContextRestored(event);
      if (!hidden) {
        this.requestFrame();
      }
    };

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', onVisibilityChange);
    }
    this.canvas.addEventListener('webglcontextlost', onContextLost);
    this.canvas.addEventListener('webglcontextrestored', onContextRestored);

    this.cleanupDomListeners.push(() => {
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      }
      this.canvas.removeEventListener('webglcontextlost', onContextLost);
      this.canvas.removeEventListener('webglcontextrestored', onContextRestored);
    });
  }

  // ── Internal: ResizeObserver ──────────────────────────────────────────────

  private attachResizeObserver(): void {
    if (typeof ResizeObserver === 'undefined') return;
    this.resizeObserver = new ResizeObserver((entries) => {
      if (this.destroyed || !this.engine) return;
      const entry = entries[0];
      const cssW = Math.max(1, Math.round(entry?.contentRect.width || this.container.clientWidth || this.cssWidth));
      const cssH = Math.max(1, Math.round(entry?.contentRect.height || this.container.clientHeight || this.cssHeight));
      const dpr = Math.max(1, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
      const devW = Math.max(1, Math.round(cssW * dpr));
      const devH = Math.max(1, Math.round(cssH * dpr));
      if (devW === this.canvas.width && devH === this.canvas.height && dpr === this.dpr) return;
      this.cssWidth = cssW;
      this.cssHeight = cssH;
      this.dpr = dpr;
      this.canvas.width = devW;
      this.canvas.height = devH;
      this.engine.resize(devW, devH, dpr);
      this.requestFrame();
    });
    this.resizeObserver.observe(this.container);
  }

  // ── Internal: Pointer / Touch / Wheel / Long-Press Gestures ───────────────

  private canvasLocalPoint(e: { clientX: number; clientY: number }): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  private fireLongPress(x: number, y: number): void {
    if (this.longPressListeners.size === 0) return;
    const coord = this.unprojectPoint({ x, y });
    if (!coord) return;
    const ev: ImmersiveMapLongPressEvent = {
      coordinate: { lng: coord.lng, lat: coord.lat },
      point: { x, y },
    };
    for (const cb of this.longPressListeners) cb(ev);
  }

  private handleTap(x: number, y: number): void {
    if (!this.engine) return;

    // 1. Pins
    const pinJson = this.engine.pick_pin_2d_json(x * this.dpr, y * this.dpr);
    if (pinJson) {
      try {
        const parsed = JSON.parse(pinJson) as { id?: string };
        const pin = parsed.id !== undefined ? this.pins.pin(Number(parsed.id)) : null;
        if (pin) {
          const ev: ImmersiveMapPinTapEvent = { pin, screenPoint: { x, y } };
          for (const cb of this.pinTapListeners) cb(ev);
          return;
        }
      } catch {
        // fall through
      }
    }

    // 2. Scene models (screen-space proximity check)
    if (this.sceneModelTapListeners.size > 0) {
      let bestModel = null;
      let bestDistSq = 26 * 26;
      for (const m of this.sceneModels.models()) {
        const pt = this.projectCoordinate({
          lng: m.coordinate.longitude,
          lat: m.coordinate.latitude,
        });
        if (!pt) continue;
        const dx = pt.x - x;
        const dy = pt.y - y;
        const d2 = dx * dx + dy * dy;
        if (d2 <= bestDistSq) {
          bestDistSq = d2;
          bestModel = m;
        }
      }
      if (bestModel) {
        const ev: ImmersiveMapSceneModelTapEvent = {
          model: bestModel,
          coordinate: bestModel.coordinate,
          screenPoint: { x, y },
        };
        for (const cb of this.sceneModelTapListeners) cb(ev);
        return;
      }
    }

    // 3. 2D App vector layers
    const layerJson = this.engine.pick_vector_layer_2d_json(x * this.dpr, y * this.dpr, 12 * this.dpr);
    if (layerJson) {
      try {
        const hit = JSON.parse(layerJson) as { layerId: string; featureId: string };
        const layer = this.layers.layer(hit.layerId);
        const coord = this.unprojectPoint({ x, y });
        if (layer && coord) {
          const ev: ImmersiveMapLayerTapEvent = {
            layer,
            shapeID: Number(hit.featureId),
            coordinate: { latitude: coord.lat, longitude: coord.lng },
            screenPoint: { x, y },
          };
          for (const cb of this.layerTapListeners) cb(ev);
          return;
        }
      } catch {
        // fall through
      }
    }

    this.camera._notifyBackgroundTap();
  }

  private cancelAllLongPressTimers(): void {
    for (const p of this.activePointers.values()) {
      if (p.longPressTimer !== null) {
        clearTimeout(p.longPressTimer);
        p.longPressTimer = null;
      }
    }
  }

  private attachGestures(): void {
    const onPointerDown = (e: PointerEvent) => {
      if (!this.engine) return;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unavailable
      }
      const pt = this.canvasLocalPoint(e);
      const now = performance.now();
      const pointer: ActivePointer = {
        x: pt.x,
        y: pt.y,
        startX: pt.x,
        startY: pt.y,
        lastTime: now,
        vx: 0,
        vy: 0,
        button: e.button,
        pointerType: e.pointerType,
        moved: false,
        longPressed: false,
        longPressTimer: null,
      };
      if (e.pointerType === 'touch' && this.activePointers.size === 0) {
        pointer.longPressTimer = setTimeout(() => {
          pointer.longPressTimer = null;
          if (!pointer.moved && this.activePointers.size === 1) {
            pointer.longPressed = true;
            this.fireLongPress(pointer.x, pointer.y);
          }
        }, 500);
      }
      this.activePointers.set(e.pointerId, pointer);
      if (this.activePointers.size === 2) {
        this.cancelAllLongPressTimers();
        const [a, b] = Array.from(this.activePointers.values());
        this.prevPinchDist = Math.hypot(b.x - a.x, b.y - a.y);
        this.prevPinchAngle = Math.atan2(b.y - a.y, b.x - a.x);
        this.prevPinchCenterX = (a.x + b.x) * 0.5;
        this.prevPinchCenterY = (a.y + b.y) * 0.5;
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      if (!this.engine) return;
      const p = this.activePointers.get(e.pointerId);
      if (!p) return;
      const pt = this.canvasLocalPoint(e);
      const dx = pt.x - p.x;
      const dy = pt.y - p.y;
      const now = performance.now();
      const dt = Math.max(0.001, (now - p.lastTime) / 1000);
      p.vx = dx / dt;
      p.vy = dy / dt;
      p.lastTime = now;
      p.x = pt.x;
      p.y = pt.y;

      const totalDist = Math.hypot(pt.x - p.startX, pt.y - p.startY);
      if (!p.moved && totalDist > 4) {
        p.moved = true;
        if (p.longPressTimer !== null) {
          clearTimeout(p.longPressTimer);
          p.longPressTimer = null;
        }
        this.engine.cancel_animations();
        this.resolveFlightCompletion(false);
        this.camera._notifyUserInteractionBegan();
      }

      if (this.activePointers.size === 1) {
        if (!p.moved) return;
        const isTiltRotate = p.button === 2 || e.altKey || e.ctrlKey;
        if (isTiltRotate) {
          if (Math.abs(dx) > 0) this.engine.rotate(-dx * 0.006, pt.x, pt.y);
          if (Math.abs(dy) > 0) this.engine.tilt(-dy * 0.005);
        } else if (p.button === 0 || p.pointerType !== 'mouse') {
          this.engine.pan(dx, dy);
        }
        this.requestFrame();
      } else if (this.activePointers.size === 2) {
        const [a, b] = Array.from(this.activePointers.values());
        const dist = Math.hypot(b.x - a.x, b.y - a.y);
        const angle = Math.atan2(b.y - a.y, b.x - a.x);
        const cx = (a.x + b.x) * 0.5;
        const cy = (a.y + b.y) * 0.5;

        const dcx = cx - this.prevPinchCenterX;
        const dcy = cy - this.prevPinchCenterY;
        const scale = this.prevPinchDist > 4 ? dist / this.prevPinchDist : 1;
        let dAngle = angle - this.prevPinchAngle;
        if (dAngle > Math.PI) dAngle -= 2 * Math.PI;
        if (dAngle < -Math.PI) dAngle += 2 * Math.PI;

        if (Math.abs(scale - 1) > 0.001) {
          this.engine.zoom_about(scale, cx, cy);
        }
        if (Math.abs(dAngle) > 0.001) {
          this.engine.rotate(dAngle, cx, cy);
        }
        if (Math.abs(scale - 1) < 0.02 && Math.abs(dAngle) < 0.02 && Math.abs(dcy) > Math.abs(dcx) * 1.5) {
          this.engine.tilt(-dcy * 0.005);
        } else if (Math.abs(dcx) > 0 || Math.abs(dcy) > 0) {
          this.engine.pan(dcx, dcy);
        }

        this.prevPinchDist = dist;
        this.prevPinchAngle = angle;
        this.prevPinchCenterX = cx;
        this.prevPinchCenterY = cy;
        this.requestFrame();
      }
    };

    const onPointerUpOrCancel = (e: PointerEvent) => {
      const p = this.activePointers.get(e.pointerId);
      if (!p) return;
      if (p.longPressTimer !== null) {
        clearTimeout(p.longPressTimer);
        p.longPressTimer = null;
      }
      this.activePointers.delete(e.pointerId);

      if (e.type === 'pointerup' && this.engine) {
        if (!p.moved && !p.longPressed) {
          if (p.button === 2) {
            this.fireLongPress(p.x, p.y);
          } else if (p.button === 0 || p.pointerType !== 'mouse') {
            this.handleTap(p.x, p.y);
          }
        } else if (p.moved && p.button === 0 && this.activePointers.size === 0) {
          if (this.engine.end_pan_with_velocity(p.vx, p.vy)) {
            this.requestFrame();
          }
        }
      }
    };

    const onWheel = (e: WheelEvent) => {
      if (!this.engine) return;
      e.preventDefault();
      this.engine.cancel_animations();
      this.resolveFlightCompletion(false);
      this.camera._notifyUserInteractionBegan();
      const pt = this.canvasLocalPoint(e);
      const factor = e.ctrlKey ? 0.01 : 0.0025;
      const scale = Math.max(0.5, Math.min(2.0, Math.exp(-e.deltaY * factor)));
      this.engine.zoom_about(scale, pt.x, pt.y);
      this.requestFrame();
    };

    const onDoubleClick = (e: MouseEvent) => {
      if (!this.engine || !this.currentSettings.camera.doubleTapZoomEnabled) return;
      const pt = this.canvasLocalPoint(e);
      this.camera._notifyUserInteractionBegan();
      if (this.engine.double_tap_zoom(pt.x, pt.y)) {
        this.requestFrame();
      }
    };

    const onContextMenu = (e: MouseEvent) => {
      e.preventDefault();
    };

    this.canvas.addEventListener('pointerdown', onPointerDown);
    this.canvas.addEventListener('pointermove', onPointerMove);
    this.canvas.addEventListener('pointerup', onPointerUpOrCancel);
    this.canvas.addEventListener('pointercancel', onPointerUpOrCancel);
    this.canvas.addEventListener('wheel', onWheel, { passive: false });
    this.canvas.addEventListener('dblclick', onDoubleClick);
    this.canvas.addEventListener('contextmenu', onContextMenu);

    this.cleanupDomListeners.push(() => {
      this.canvas.removeEventListener('pointerdown', onPointerDown);
      this.canvas.removeEventListener('pointermove', onPointerMove);
      this.canvas.removeEventListener('pointerup', onPointerUpOrCancel);
      this.canvas.removeEventListener('pointercancel', onPointerUpOrCancel);
      this.canvas.removeEventListener('wheel', onWheel);
      this.canvas.removeEventListener('dblclick', onDoubleClick);
      this.canvas.removeEventListener('contextmenu', onContextMenu);
    });
  }
}
