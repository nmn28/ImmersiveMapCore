// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

import {
  ENDURE_CLUSTER_OUTPUT_STRIDE,
  ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
  ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
  type EndureClusterInputPoint,
  type EndureClusterItem,
  type EndureStylePreset,
  type ImmKitV2Directory,
  type ImmKitV2Header,
  type Rgba,
} from './types.js';

/** Raw frame telemetry returned by `MapWebEngine.render()`. */
export interface WasmRenderStats {
  readonly drawnTiles: number;
  readonly visibleTiles: number;
  readonly frameMs: number;
  readonly backend: string;
  readonly isLoading: boolean;
  readonly isFading: boolean;
  readonly needsContinuousRedraw: boolean;
  readonly hasAmbientAnimation?: boolean;
  readonly frameCount?: number;
  readonly spherical: boolean;
  readonly targetZoom: number;
  readonly reliefRevision: number;
}

/** Typed interface matching the `wasm-pack` generated `MapWebEngine` class. */
export interface WasmMapEngine {
  render(): WasmRenderStats;
  resize(w: number, h: number, dpr: number): void;
  backend_name(): string;
  destroy(): void;
  free?(): void;
  frame_count?(): number;
  has_ambient_animation?(): boolean;
  advance_animations(now_sec: number): boolean;

  set_style_bytes(bytes: Uint8Array): void;
  set_endure_style_preset(preset: string): void;
  set_tile_addresses(template: string, max_zoom: number): void;
  set_terrain_source(template: string, max_zoom: number, encoding: string): void;
  set_ground_relief(enabled: boolean, exaggeration: number): void;
  set_model_archive(url: string | undefined): void;
  set_landmark_archive(url: string | undefined): void;
  set_tree_model(bytes: Uint8Array): boolean;
  set_label_assets(
    bold_webp: Uint8Array,
    thin_webp: Uint8Array,
    poi_webp: Uint8Array,
    bold_json: string,
    thin_json: string,
  ): void;
  set_labels_enabled(enabled: boolean): void;
  set_buildings_minimum_zoom(min_zoom: number): void;
  set_save_data?(enabled: boolean): void;
  elevation(lng: number, lat: number): number | undefined;
  relief_revision(): number;

  set_external_workers(enabled: boolean): void;
  parse_config_revision(): number;
  export_parse_config_json(): string;
  set_remote_archive_max_zoom(max_zoom: number): void;
  drain_pending_tile_jobs_json(max_jobs: number): string;
  submit_prepared_tile(
    z: number,
    x: number,
    y: number,
    revision: number,
    prepared_bytes: Uint8Array,
    seconds: number,
  ): void;
  submit_missing_tile(z: number, x: number, y: number, revision: number): void;
  submit_failed_tile(z: number, x: number, y: number, revision: number, error: string): void;
  drain_pending_terrain_jobs_json(max_jobs: number): string;
  submit_decoded_terrain(z: number, x: number, y: number, terrain_bytes: Uint8Array): void;
  submit_missing_terrain(z: number, x: number, y: number): void;
  submit_failed_terrain(z: number, x: number, y: number, error: string): void;

  camera_state(): Float64Array;
  set_camera_position(
    lat: number,
    lon: number,
    zoom: number,
    bearing_rad: number,
    pitch_rad: number,
  ): void;
  fly_to(
    lat: number,
    lon: number,
    zoom: number,
    bearing_rad: number,
    pitch_rad: number,
    duration_sec: number,
  ): boolean;
  fit_bounds(
    south: number,
    west: number,
    north: number,
    east: number,
    pad_top: number,
    pad_left: number,
    pad_bottom: number,
    pad_right: number,
    max_zoom: number,
    duration_sec: number,
  ): void;
  project(lng: number, lat: number): Float32Array | undefined;
  project_at_altitude(lng: number, lat: number, altitude_meters: number): Float32Array | undefined;
  unproject(x: number, y: number): Float64Array | undefined;
  pan(dx: number, dy: number): void;
  end_pan_with_velocity(vx: number, vy: number): boolean;
  zoom_about(scale: number, cx: number, cy: number): void;
  rotate(delta_rad: number, cx: number, cy: number): void;
  tilt(delta_rad: number): void;
  double_tap_zoom(cx: number, cy: number): boolean;
  cancel_animations(): void;
  set_globe_enabled(enabled: boolean): void;

  set_scene_model_from_glb(
    id: number,
    glb_bytes: Uint8Array,
    lng: number,
    lat: number,
    elev_m: number,
    bearing_deg: number,
    pitch_deg: number,
    roll_deg: number,
    scale: number,
    visible: boolean,
  ): void;
  update_scene_model(
    id: number,
    lng: number,
    lat: number,
    elev_m: number,
    bearing_deg: number,
    pitch_deg: number,
    roll_deg: number,
    scale: number,
    visible: boolean,
    joint_matrices: Float32Array | undefined,
  ): boolean;
  set_scene_model_visible(id: number, visible: boolean): boolean;
  remove_scene_model(id: number): boolean;
  scene_model_local_bounds(id: number): Float32Array | undefined;

  set_hidden_building_ids(ids: Float64Array): void;
  set_procedural_covered_tiles(tiles_json: string): void;
  model_archive_replaced_osm_ids(): Float64Array;
  set_shadows_enabled(enabled: boolean): void;
  set_endure_environment_json(json: string): void;
  set_procedural_building_textures(
    pal_rgba: Uint8Array,
    pal_w: number,
    pal_h: number,
    fac_rgba: Uint8Array,
    fac_w: number,
    fac_h: number,
  ): void;
  set_procedural_building_textures_png(palette_png: Uint8Array, facade_png: Uint8Array): void;
  upsert_procedural_building_tile(
    key: string,
    lat: number,
    lng: number,
    verts: Float32Array,
    opaque_idx: Uint32Array,
    contact_idx: Uint32Array,
    byte_budget: number,
    building_anchors?: Float32Array,
    building_spans_json?: string,
  ): void;
  endure_debug_ground_contact_error_json(): string;
  remove_procedural_building_tile(key: string): boolean;
  upsert_ground_water_tile(
    key: string,
    lat: number,
    lng: number,
    verts: Float32Array,
    idx: Uint32Array,
  ): void;
  remove_ground_water_tile(key: string): boolean;
  register_instanced_mesh(
    asset_id: string,
    verts: Float32Array,
    idx: Uint32Array,
    tex_rgba: Uint8Array | undefined,
    tex_w: number,
    tex_h: number,
  ): void;
  set_instanced_batch_json(batch_key: string, asset_id: string, instances_json: string): void;
  remove_instanced_batch(batch_key: string): boolean;
  set_kit_palette_png(palette_id: string, png_bytes: Uint8Array): void;
  set_kit_palette_rgba(palette_id: string, rgba: Uint8Array, width: number, height: number): void;
  register_kit_module(
    module_key: string,
    palette_id: string,
    vertices: Float32Array,
    std_indices: Uint32Array,
    night_indices: Uint32Array,
  ): void;
  load_kit_pack_immkit(pack_name: string, bytes: Uint8Array): number;
  has_kit_pack_immkit(pack_name: string): boolean;
  register_kit_module_from_immkit(
    pack_name: string,
    module_id: string,
    module_key: string,
    palette_id: string,
  ): boolean;
  unload_kit_pack_immkit(pack_name: string): void;
  parse_immkit_v2_header(bytes: Uint8Array): string;
  parse_immkit_v2_directory(bytes: Uint8Array): string;
  register_kit_module_immkit_v2_chunk(
    module_key: string,
    palette_id: string,
    vertex_count: number,
    std_index_count: number,
    night_index_count: number,
    codec: number,
    chunk_bytes: Uint8Array,
  ): boolean;
  set_kit_mesh_budget_bytes(budget_bytes: number): void;
  has_kit_module(module_key: string): boolean;
  upsert_kit_tile_instances(
    tile_key: string,
    tile_lat: number,
    tile_lng: number,
    instances: Float32Array,
    ranges_json: string,
    building_spans_json?: string,
  ): void;
  remove_kit_tile_instances(tile_key: string): void;
  clear_kit_tile_instances(): void;
  get_endure_gpu_stats_json(): string;
  set_weather_state_json(json: string): void;
  set_draped_routes_json(json: string): void;
  set_overlay_volumes_json(json: string): void;
  pick_json(x: number, y: number): string | undefined;
  set_highlighted_building_seed(seed: number): void;
  endure_gpu_bytes(): number;
  needs_continuous_redraw(): boolean;

  set_pins_2d_json(json: string): void;
  pick_pin_2d_json(x: number, y: number): string | undefined;
  set_user_location(
    lng: number,
    lat: number,
    accuracy_m: number,
    heading_deg: number | undefined,
    visible: boolean,
  ): void;
  set_geojson_polygons_2d_json(layer_id: string, json: string): void;
  set_polylines_2d_json(layer_id: string, json: string): void;
  set_circles_2d_json(layer_id: string, json: string): void;
  remove_vector_layer_2d(layer_id: string): boolean;
  pick_vector_layer_2d_json(x: number, y: number, radius_px: number): string | undefined;
  set_raster_overlay(
    id: string,
    url_template: string,
    min_zoom: number,
    max_zoom: number,
    opacity: number,
    fade_start: number,
    fade_end: number,
    visible: boolean,
  ): void;
  remove_raster_overlay(id: string): boolean;
  set_mvt_route_overlay_json(json: string): void;
  refresh_mvt_route_overlay(id: string): boolean;
  remove_mvt_route_overlay(id: string): boolean;
  pick_mvt_routes_json(x: number, y: number, radius_px: number): string;
}

export interface WasmMapWebModule {
  default: (moduleOrPath?: unknown) => Promise<unknown>;
  MapWebEngine: {
    create(
      canvas: HTMLCanvasElement,
      width: number,
      height: number,
      dpr: number,
      style_bytes: Uint8Array,
      tile_url_template: string,
      max_zoom: number,
      forced_backend?: string,
    ): Promise<WasmMapEngine>;
  };
  endure_style_bytes(preset: string): Uint8Array;
  cluster_points_flat(
    lngs_lats_ids: Float64Array,
    zoom: number,
    radius_px: number,
    max_zoom: number,
  ): Float64Array;
  route_activity_color_rgba(activity_type: string): Float32Array;
  parse_immkit_v2_header(bytes: Uint8Array): string;
  parse_immkit_v2_directory(bytes: Uint8Array): string;
}

/** Exact fetch & compile timings for the `map-web` WebAssembly module. */
export interface WasmLoadTimings {
  readonly wasmFetchStartMs: number | null;
  readonly wasmFetchedMs: number | null;
  readonly wasmCompiledMs: number | null;
  readonly wasPreloaded: boolean;
}

let loadedWasm: WasmMapWebModule | null = null;
let loadPromise: Promise<WasmMapWebModule> | null = null;
let compiledModulePromise: Promise<WebAssembly.Module> | null = null;
let compiledModuleUrlKey: string | null = null;

let wasmFetchStartMs: number | null = null;
let wasmFetchedMs: number | null = null;
let wasmCompiledMs: number | null = null;
let wasPreloadedFlag = false;

function nowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

export function resolveWasmUrl(customWasmUrl?: string | URL): string | URL {
  return customWasmUrl ?? new URL('./map_web_bg.wasm', import.meta.url);
}

function compileMapWasmInternal(
  customWasmUrl: string | URL | undefined,
  isPreloadCall: boolean,
): Promise<WebAssembly.Module> {
  const url = resolveWasmUrl(customWasmUrl);
  const urlKey = String(url);
  if (compiledModulePromise && compiledModuleUrlKey === urlKey) {
    return compiledModulePromise;
  }
  if (isPreloadCall) {
    wasPreloadedFlag = true;
  }
  compiledModuleUrlKey = urlKey;
  wasmFetchStartMs = nowMs();
  wasmFetchedMs = null;
  wasmCompiledMs = null;

  const promise = (async (): Promise<WebAssembly.Module> => {
    const fetchResponse = async (): Promise<Response> => {
      const res = await fetch(url);
      wasmFetchedMs = nowMs();
      if (!res.ok) {
        throw new Error(`Failed to fetch map-web WASM (${res.status}): ${urlKey}`);
      }
      return res;
    };

    let compiled: WebAssembly.Module;
    if (typeof WebAssembly.compileStreaming === 'function') {
      try {
        compiled = await WebAssembly.compileStreaming(fetchResponse());
      } catch {
        // Fallback when server lacks `application/wasm` MIME type or streaming is unsupported.
        const res = await fetch(url);
        wasmFetchedMs = nowMs();
        if (!res.ok) {
          throw new Error(`Failed to fetch map-web WASM (${res.status}): ${urlKey}`);
        }
        const buf = await res.arrayBuffer();
        compiled = await WebAssembly.compile(buf);
      }
    } else {
      const res = await fetchResponse();
      const buf = await res.arrayBuffer();
      compiled = await WebAssembly.compile(buf);
    }

    wasmCompiledMs = nowMs();
    return compiled;
  })().catch((err) => {
    if (compiledModulePromise === promise) {
      compiledModulePromise = null;
      compiledModuleUrlKey = null;
    }
    throw err;
  });

  compiledModulePromise = promise;
  return promise;
}

/**
 * Starts streaming fetch + compilation of `map_web_bg.wasm` early via
 * `WebAssembly.compileStreaming` (deduplicated singleton). Subsequent calls to
 * `ImmersiveMap.create()` / `ensureWasmLoaded()` reuse the already-compiled
 * (or in-flight) `WebAssembly.Module` without re-fetching or re-compiling.
 */
export function preloadMapWasm(customWasmUrl?: string | URL): Promise<WebAssembly.Module> {
  return compileMapWasmInternal(customWasmUrl, true);
}

/** Returns exact WASM fetch/compile timestamps and whether `preloadMapWasm` ran first. */
export function getWasmLoadTimings(): WasmLoadTimings {
  return {
    wasmFetchStartMs,
    wasmFetchedMs,
    wasmCompiledMs,
    wasPreloaded: wasPreloadedFlag,
  };
}

/**
 * Loads and initializes the `map-web` WebAssembly module once, reusing any
 * preloaded `WebAssembly.Module` from `preloadMapWasm()`.
 * Uses `new URL('./map_web_bg.wasm', import.meta.url)` so Webpack 5, Turbopack,
 * Vite, and native ESM browsers all resolve the adjacent `.wasm` asset cleanly.
 */
export async function ensureWasmLoaded(customWasmUrl?: string | URL): Promise<WasmMapWebModule> {
  if (loadedWasm) return loadedWasm;
  if (!loadPromise) {
    loadPromise = (async () => {
      const [mod, compiledModule] = await Promise.all([
        // @ts-ignore: ./map_web.js is copied alongside the compiled dist output by build.sh
        import('./map_web.js') as unknown as Promise<WasmMapWebModule>,
        compileMapWasmInternal(customWasmUrl, false),
      ]);
      await mod.default({ module_or_path: compiledModule });
      loadedWasm = mod;
      return mod;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  return loadPromise;
}

/** Synchronous peek at the initialized WASM module (`null` before `ensureWasmLoaded()`). */
export function getLoadedWasm(): WasmMapWebModule | null {
  return loadedWasm;
}

/**
 * Parses the 32-byte IMKT v2 header via the loaded WASM module without retaining bytes.
 * Requires `ensureWasmLoaded()` to have completed.
 */
export function parseImmKitV2Header(bytes: Uint8Array): ImmKitV2Header {
  if (!loadedWasm) {
    throw new Error('map-web WASM is not initialized yet; call ensureWasmLoaded() first');
  }
  return JSON.parse(loadedWasm.parse_immkit_v2_header(bytes)) as ImmKitV2Header;
}

/**
 * Parses an IMKT v2 prefix directory (`[0 .. dirEndOffset]`) via the loaded WASM module,
 * returning lightweight entry metadata and immediately dropping raw header bytes.
 */
export function parseImmKitV2Directory(bytes: Uint8Array): ImmKitV2Directory {
  if (!loadedWasm) {
    throw new Error('map-web WASM is not initialized yet; call ensureWasmLoaded() first');
  }
  return JSON.parse(loadedWasm.parse_immkit_v2_directory(bytes)) as ImmKitV2Directory;
}

const PRESET_SENTINEL_PREFIX = 'ENPR:';
const textEncoder = typeof TextEncoder !== 'undefined' ? new TextEncoder() : null;
const textDecoder = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;

function encodeAscii(str: string): Uint8Array {
  if (textEncoder) return textEncoder.encode(str);
  const out = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0xff;
  return out;
}

/** Extracts the preset name if `bytes` is a deferred `ENPR:<preset>` sentinel. */
export function parsePresetSentinel(bytes: Uint8Array): EndureStylePreset | null {
  if (bytes.length < PRESET_SENTINEL_PREFIX.length + 1) return null;
  if (
    bytes[0] !== 0x45 || // E
    bytes[1] !== 0x4e || // N
    bytes[2] !== 0x50 || // P
    bytes[3] !== 0x52 || // R
    bytes[4] !== 0x3a // :
  ) {
    return null;
  }
  const rest = textDecoder
    ? textDecoder.decode(bytes.subarray(5))
    : String.fromCharCode(...bytes.subarray(5));
  if (rest === 'light' || rest === 'dark' || rest === 'ancient-light' || rest === 'ancient-dark') {
    return rest;
  }
  return null;
}

/**
 * Returns validated `.imstyle` bytes for an Endure preset (`light`, `dark`,
 * `ancient-light`, `ancient-dark`).
 *
 * When WASM is already initialized, returns the exact Rust-generated `.imstyle` bytes;
 * when called synchronously before `ImmersiveMap.create()` finishes loading WASM,
 * returns a lightweight `ENPR:<preset>` sentinel automatically expanded by
 * `ImmersiveMap.create()`, `map.setSettings()`, and Rust's `MapWebEngine`.
 */
export function endureStyleBytes(preset: EndureStylePreset): Uint8Array {
  if (loadedWasm) {
    return loadedWasm.endure_style_bytes(preset);
  }
  return encodeAscii(`${PRESET_SENTINEL_PREFIX}${preset}`);
}

/** Maps an Endure `activity_type` to its crisp route palette RGBA tuple in `[0, 1]`. */
export function routeActivityColor(activityType: string): Rgba {
  if (loadedWasm) {
    const arr = loadedWasm.route_activity_color_rgba(activityType);
    if (arr.length >= 4) return [arr[0], arr[1], arr[2], arr[3]];
  }
  switch (activityType.toLowerCase()) {
    case 'run':
    case 'running':
    case 'trail_run':
      return [0.98, 0.34, 0.14, 0.92];
    case 'hike':
    case 'hiking':
    case 'trek':
      return [0.22, 0.72, 0.36, 0.92];
    case 'bike':
    case 'ride':
    case 'cycling':
    case 'mtb':
    case 'gravel':
      return [0.14, 0.56, 0.96, 0.92];
    case 'ski':
    case 'skiing':
    case 'backcountry_ski':
    case 'nordic_ski':
      return [0.05, 0.76, 0.88, 0.92];
    case 'walk':
    case 'walking':
      return [0.64, 0.32, 0.88, 0.92];
    case 'swim':
    case 'paddle':
    case 'kayak':
      return [0.08, 0.62, 0.82, 0.92];
    default:
      return [0.96, 0.45, 0.22, 0.9];
  }
}

/** Zoom-interpolated raster overlay opacity matching `map_render::compute_raster_zoom_opacity`. */
export function computeRasterZoomOpacity(
  baseOpacity: number,
  zoom: number,
  fadeStartZoom: number,
  fadeEndZoom: number,
): number {
  const clamped = Math.max(0, Math.min(1, baseOpacity));
  if (fadeStartZoom === fadeEndZoom || fadeEndZoom <= fadeStartZoom) {
    return clamped;
  }
  if (zoom <= fadeStartZoom) return clamped;
  if (zoom >= fadeEndZoom) return 0;
  const t = (zoom - fadeStartZoom) / (fadeEndZoom - fadeStartZoom);
  return clamped * (1 - t);
}

/**
 * Zero-JSON flat-buffer spatial clustering backed by `ImmersiveMapCore`'s
 * `map_frame::cluster::cluster_points_flat`.
 */
export function clusterPointsFlat(
  lngsLatsIds: Float64Array | readonly number[],
  zoom: number,
  radiusPx: number = ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
  maxZoom: number = ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
): Float64Array {
  const input = lngsLatsIds instanceof Float64Array ? lngsLatsIds : Float64Array.from(lngsLatsIds);
  if (loadedWasm) {
    return loadedWasm.cluster_points_flat(input, zoom, radiusPx, maxZoom);
  }
  // Exact fallback if called before WASM finishes initializing (e.g. during SSR/pre-init).
  const count = Math.floor(input.length / 3);
  if (count === 0) return new Float64Array(0);
  if (zoom > maxZoom || radiusPx <= 0) {
    const out = new Float64Array(count * ENDURE_CLUSTER_OUTPUT_STRIDE);
    for (let i = 0; i < count; i++) {
      const o = i * ENDURE_CLUSTER_OUTPUT_STRIDE;
      out[o] = input[i * 3 + 2];
      out[o + 1] = input[i * 3];
      out[o + 2] = input[i * 3 + 1];
      out[o + 3] = 1;
      out[o + 4] = 0;
      out[o + 5] = zoom;
      out[o + 6] = input[i * 3 + 2];
    }
    return out;
  }
  const worldPx = 512 * Math.pow(2, Math.max(0, Math.min(24, zoom)));
  const pxX = new Float64Array(count);
  const pxY = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const lng = input[i * 3];
    const lat = Math.max(-85.05112878, Math.min(85.05112878, input[i * 3 + 1]));
    const sinLat = Math.sin((lat * Math.PI) / 180);
    pxX[i] = ((lng + 180) / 360) * worldPx;
    pxY[i] = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * worldPx;
  }
  const visited = new Uint8Array(count);
  const rSq = radiusPx * radiusPx;
  const rows: number[] = [];
  for (let i = 0; i < count; i++) {
    if (visited[i]) continue;
    visited[i] = 1;
    let sumX = pxX[i];
    let sumY = pxY[i];
    let members = 1;
    let maxDist = 0;
    const firstId = input[i * 3 + 2];
    for (let j = i + 1; j < count; j++) {
      if (visited[j]) continue;
      const dx = pxX[j] - pxX[i];
      const dy = pxY[j] - pxY[i];
      const d2 = dx * dx + dy * dy;
      if (d2 <= rSq) {
        visited[j] = 1;
        sumX += pxX[j];
        sumY += pxY[j];
        members++;
        const d = Math.sqrt(d2);
        if (d > maxDist) maxDist = d;
      }
    }
    if (members === 1) {
      rows.push(firstId, input[i * 3], input[i * 3 + 1], 1, 0, zoom, firstId);
    } else {
      const mx = sumX / members;
      const my = sumY / members;
      const lng = (mx / worldPx) * 360 - 180;
      const n = Math.PI - (2 * Math.PI * my) / worldPx;
      const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
      const expZ =
        maxDist <= 1e-9
          ? Math.max(maxZoom + 1, Math.floor(zoom) + 1)
          : Math.min(
              maxZoom + 1,
              Math.max(Math.floor(zoom) + 1, Math.ceil(zoom + Math.log2(radiusPx / maxDist))),
            );
      rows.push(0x8000000000000 + i, lng, lat, members, 1, expZ, firstId);
    }
  }
  return Float64Array.from(rows);
}

/**
 * Deterministic Mercator pixel-grid spatial clustering powered by Rust/WASM
 * (`map_frame::cluster::cluster_points_flat`), matching MapLibre and native Android/iOS.
 */
export function clusterPoints<TId extends number | string = number>(
  points: readonly EndureClusterInputPoint<TId>[],
  zoom: number,
  radiusPx: number = ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
  maxZoom: number = ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
): EndureClusterItem<TId>[] {
  if (points.length === 0) return [];
  const flatIn = new Float64Array(points.length * 3);
  const idByIndex: TId[] = new Array(points.length);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    flatIn[i * 3] = p.lng;
    flatIn[i * 3 + 1] = p.lat;
    flatIn[i * 3 + 2] = i;
    idByIndex[i] = p.id;
  }
  const flatOut = clusterPointsFlat(flatIn, zoom, radiusPx, maxZoom);
  const itemCount = Math.floor(flatOut.length / ENDURE_CLUSTER_OUTPUT_STRIDE);
  const out: EndureClusterItem<TId>[] = new Array(itemCount);
  for (let i = 0; i < itemCount; i++) {
    const o = i * ENDURE_CLUSTER_OUTPUT_STRIDE;
    const rawId = flatOut[o];
    const lng = flatOut[o + 1];
    const lat = flatOut[o + 2];
    const count = Math.round(flatOut[o + 3]);
    const isCluster = flatOut[o + 4] >= 0.5;
    const expansionZoom = flatOut[o + 5];
    const firstIdx = Math.max(0, Math.min(points.length - 1, Math.round(flatOut[o + 6])));
    const firstMemberId = idByIndex[firstIdx];
    out[i] = {
      id: isCluster ? rawId : firstMemberId,
      lng,
      lat,
      count,
      isCluster,
      expansionZoom,
      firstMemberId,
    };
  }
  return out;
}
