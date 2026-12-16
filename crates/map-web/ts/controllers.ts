// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

import {
  ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
  ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
  type ClosedRange,
  type EndureBuildingPickSpan,
  type EndureClusterInputPoint,
  type EndureClusterItem,
  type EndureDrapedRoute,
  type EndureEnvironmentConfig,
  type EndureGpuStats,
  type EndureGroundContactReport,
  type EndureGroundWaterTileInput,
  type EndureInstanceInput,
  type EndureInstancedAssetMesh,
  type EndureKitModuleMeshInput,
  type EndureKitTileInstancesInput,
  type EndureMvtRouteHit,
  type EndureMvtRouteOverlayConfig,
  type EndureOverlayVolume,
  type EndurePickResult,
  type EndureProceduralBuildingTileInput,
  type EndureRasterOverlayConfig,
  type EndureStylePreset,
  type EndureTextureSource,
  type EndureUserLocation,
  type EndureWeatherConfig,
  type GeoCoordinate,
  type ImmKitV2Directory,
  type ImmKitV2Header,
  type ImmersiveMapGeoJSONSource,
  type ImmersiveMapLayer as _ImmersiveMapLayer,
  type ImmersiveMapLayerOptions,
  type ImmersiveMapPin as _ImmersiveMapPin,
  type ImmersiveMapPinOptions,
  type ImmersiveMapPoint,
  type ImmersiveMapPointStyle as _ImmersiveMapPointStyle,
  type ImmersiveMapPointStyleOptions,
  type ImmersiveMapPolygon,
  type ImmersiveMapPolygonStyle as _ImmersiveMapPolygonStyle,
  type ImmersiveMapPolygonStyleOptions,
  type ImmersiveMapPolyline,
  type ImmersiveMapPolylineStyle as _ImmersiveMapPolylineStyle,
  type ImmersiveMapPolylineStyleOptions,
  type ImmersiveMapSceneModel as _ImmersiveMapSceneModel,
  type ImmersiveMapSceneModelOptions,
  type ImmersiveMapSceneModelSource as _ImmersiveMapSceneModelSource,
  type ImmersiveMapShapesSource,
  type PinCountBadge,
  type PinImage,
  type PinImageSource as _PinImageSource,
  type Rgba,
  type SceneModelAssetFormat,
  type SceneModelOrientation,
  type SceneModelPose,
} from './types.js';
import { clusterPoints, getLoadedWasm, type WasmMapEngine } from './wasmBridge.js';

// ── Texture Extraction Helper ───────────────────────────────────────────────

interface ExtractedRgba {
  readonly rgba: Uint8Array;
  readonly width: number;
  readonly height: number;
}

function textureSourceToRgba(source: EndureTextureSource): ExtractedRgba | null {
  if (!source || typeof source !== 'object') return null;
  if ('png' in source) {
    return null;
  }
  if ('rgba' in source) {
    return { rgba: source.rgba, width: source.width, height: source.height };
  }
  const w = source.width;
  const h = source.height;
  if (!w || !h) return null;
  if (typeof document === 'undefined') return null;
  const canvas =
    source instanceof HTMLCanvasElement
      ? source
      : (() => {
          const c = document.createElement('canvas');
          c.width = w;
          c.height = h;
          const ctx = c.getContext('2d');
          ctx?.drawImage(source, 0, 0);
          return c;
        })();
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  const data = ctx.getImageData(0, 0, w, h).data;
  return {
    rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
    width: w,
    height: h,
  };
}

const pinColorCache = new WeakMap<object, Rgba>();

function extractPinColor(image: PinImage | null, fallback: Rgba): Rgba {
  if (!image || typeof image !== 'object') return fallback;
  const cached = pinColorCache.get(image);
  if (cached) return cached;
  try {
    if (typeof HTMLCanvasElement !== 'undefined' && image instanceof HTMLCanvasElement) {
      const ctx = image.getContext('2d');
      if (ctx && image.width >= 4 && image.height >= 4) {
        // Sample inside the colored ring/disc (25% off-center avoids center glyph pixels)
        const sx = Math.floor(image.width * 0.28);
        const sy = Math.floor(image.height * 0.5);
        const px = ctx.getImageData(sx, sy, 1, 1).data;
        if (px[3] > 32) {
          const rgba: Rgba = [px[0] / 255, px[1] / 255, px[2] / 255, px[3] / 255];
          pinColorCache.set(image, rgba);
          return rgba;
        }
      }
    }
  } catch {
    // Tainted canvas or non-2D context
  }
  return fallback;
}

// ── Pins ────────────────────────────────────────────────────────────────────

function isPinImageSource(v: PinImageSource | PinImage): v is PinImageSource {
  return typeof v === 'object' && v !== null && 'kind' in v && (v.kind === 'image' || v.kind === 'remote');
}

export type ImmersiveMapLayer = _ImmersiveMapLayer;
export type ImmersiveMapPin = _ImmersiveMapPin;
export type ImmersiveMapPointStyle = _ImmersiveMapPointStyle;
export type ImmersiveMapPolygonStyle = _ImmersiveMapPolygonStyle;
export type ImmersiveMapPolylineStyle = _ImmersiveMapPolylineStyle;
export type ImmersiveMapSceneModel = _ImmersiveMapSceneModel;
export type ImmersiveMapSceneModelSource = _ImmersiveMapSceneModelSource;
export type PinImageSource = _PinImageSource;

export const PinImageSource: Readonly<{
  image(image: PinImage): PinImageSource;
  remote(url: string | URL, placeholder?: PinImage | null): PinImageSource;
  remoteURL(source: PinImageSource): string | null;
}> = Object.freeze({
  image(image: PinImage): PinImageSource {
    return Object.freeze({ kind: 'image', image });
  },
  remote(url: string | URL, placeholder: PinImage | null = null): PinImageSource {
    return Object.freeze({ kind: 'remote', url: String(url), placeholder });
  },
  remoteURL(source: PinImageSource): string | null {
    return source.kind === 'remote' ? source.url : null;
  },
});

export function pinCountBadge(count: number): PinCountBadge {
  return Object.freeze({ count: Math.max(0, Math.floor(count)) });
}

export const ImmersiveMapPin: Readonly<{
  make(options: ImmersiveMapPinOptions): ImmersiveMapPin;
  with(pin: ImmersiveMapPin, values: Partial<Omit<ImmersiveMapPin, 'id'>>): ImmersiveMapPin;
  remote(
    id: number,
    latitude: number,
    longitude: number,
    imageURL: string | URL,
    options?: Omit<ImmersiveMapPinOptions, 'id' | 'coordinate' | 'image'> & {
      readonly placeholder?: PinImage | null;
    },
  ): ImmersiveMapPin;
}> = Object.freeze({
  make(options: ImmersiveMapPinOptions): ImmersiveMapPin {
    const source: PinImageSource = isPinImageSource(options.image)
      ? options.image
      : PinImageSource.image(options.image);
    const img = source.kind === 'image' ? source.image : source.placeholder;
    return Object.freeze({
      id: options.id,
      coordinate: options.coordinate,
      imageSource: source,
      image: img,
      countBadge: options.countBadge ?? null,
      borderColor: options.borderColor ?? null,
      screenSizeScale: options.screenSizeScale ?? 1,
      isSelected: options.isSelected ?? false,
      drawPriority: options.drawPriority ?? 0,
      clusterPolicy: options.clusterPolicy ?? 'none',
    });
  },
  with(pin: ImmersiveMapPin, values: Partial<Omit<ImmersiveMapPin, 'id'>>): ImmersiveMapPin {
    return Object.freeze({ ...pin, ...values });
  },
  remote(
    id: number,
    latitude: number,
    longitude: number,
    imageURL: string | URL,
    options?: Omit<ImmersiveMapPinOptions, 'id' | 'coordinate' | 'image'> & {
      readonly placeholder?: PinImage | null;
    },
  ): ImmersiveMapPin {
    return ImmersiveMapPin.make({
      id,
      coordinate: { latitude, longitude },
      image: PinImageSource.remote(imageURL, options?.placeholder ?? null),
      countBadge: options?.countBadge,
      borderColor: options?.borderColor,
      screenSizeScale: options?.screenSizeScale,
      isSelected: options?.isSelected,
      drawPriority: options?.drawPriority,
      clusterPolicy: options?.clusterPolicy,
    });
  },
});

export class ImmersiveMapPinsController {
  private readonly pinsById = new Map<number, ImmersiveMapPin>();
  private syncFn: ((pins: readonly ImmersiveMapPin[]) => void) | null = null;

  /** @internal */
  _attachSync(fn: ((pins: readonly ImmersiveMapPin[]) => void) | null): void {
    this.syncFn = fn;
    if (fn && this.pinsById.size > 0) {
      fn(Array.from(this.pinsById.values()));
    }
  }

  private flush(): void {
    this.syncFn?.(Array.from(this.pinsById.values()));
  }

  add(pins: ImmersiveMapPin | readonly ImmersiveMapPin[]): void {
    const list = Array.isArray(pins) ? pins : [pins];
    for (const p of list) this.pinsById.set(p.id, p);
    this.flush();
  }

  set(pins: readonly ImmersiveMapPin[]): void {
    this.pinsById.clear();
    for (const p of pins) this.pinsById.set(p.id, p);
    this.flush();
  }

  upsert(pins: readonly ImmersiveMapPin[]): void {
    for (const p of pins) this.pinsById.set(p.id, p);
    this.flush();
  }

  move(id: number, coordinate: GeoCoordinate): void {
    const existing = this.pinsById.get(id);
    if (!existing) return;
    this.pinsById.set(id, ImmersiveMapPin.with(existing, { coordinate }));
    this.flush();
  }

  pin(id: number): ImmersiveMapPin | null {
    return this.pinsById.get(id) ?? null;
  }

  update(
    id: number,
    values: { readonly image?: PinImage; readonly borderColor?: Rgba; readonly isSelected?: boolean },
  ): void {
    const existing = this.pinsById.get(id);
    if (!existing) return;
    this.pinsById.set(
      id,
      ImmersiveMapPin.with(existing, {
        image: values.image ?? existing.image,
        borderColor: values.borderColor ?? existing.borderColor,
        isSelected: values.isSelected ?? existing.isSelected,
      }),
    );
    this.flush();
  }

  remove(ids: number | readonly number[]): void {
    const list = Array.isArray(ids) ? ids : [ids];
    for (const id of list) this.pinsById.delete(id);
    this.flush();
  }

  clear(): void {
    this.pinsById.clear();
    this.flush();
  }

  dispose(): void {
    this.syncFn = null;
    this.pinsById.clear();
  }

  /** @internal Serializes active pins to `set_pins_2d_json` payload. */
  static serializePins2D(pins: readonly ImmersiveMapPin[]): string {
    const wire = pins.map((pin) => {
      const isCluster = pin.countBadge !== null && pin.countBadge.count > 1;
      const count = pin.countBadge?.count ?? 1;
      const fallback: Rgba = isCluster ? [0.98, 0.45, 0.09, 1.0] : [0.18, 0.48, 0.96, 1.0];
      const colorRgba = extractPinColor(pin.image, fallback);
      const strokeRgba: Rgba = pin.borderColor ?? [1, 1, 1, 1];
      const baseRadius = isCluster ? 16 : 12;
      return {
        id: String(pin.id),
        lng: pin.coordinate.longitude,
        lat: pin.coordinate.latitude,
        colorRgba,
        strokeRgba,
        radiusPx: Math.max(5, baseRadius * (pin.screenSizeScale || 1)),
        strokePx: pin.isSelected ? 3 : 2,
        isCluster,
        count,
        selected: pin.isSelected,
        category: '',
        title: '',
        subtitle: '',
        drawPriority: pin.drawPriority,
      };
    });
    return JSON.stringify(wire);
  }
}

// ── 2D Vector Layers ────────────────────────────────────────────────────────

const DEFAULT_POLYGON_STYLE: ImmersiveMapPolygonStyle = Object.freeze({
  fillColor: [0.2, 0.5, 0.95, 0.25] as Rgba,
  strokeColor: [0.2, 0.5, 0.95, 0.9] as Rgba,
  strokeWidthPoints: 2,
});

const DEFAULT_POLYLINE_STYLE: ImmersiveMapPolylineStyle = Object.freeze({
  color: [0.2, 0.5, 0.95, 1.0] as Rgba,
  widthPoints: 3,
});

const DEFAULT_POINT_STYLE: ImmersiveMapPointStyle = Object.freeze({
  color: [0.2, 0.5, 0.95, 1.0] as Rgba,
  radiusPoints: 4,
  strokeColor: [1, 1, 1, 1] as Rgba,
  strokeWidthPoints: 1,
});

const DEFAULT_ZOOM_RANGE: ClosedRange = Object.freeze({ lowerBound: 0, upperBound: 30 });

export const ImmersiveMapPolygonStyle = Object.freeze({
  make(options?: ImmersiveMapPolygonStyleOptions): ImmersiveMapPolygonStyle {
    return Object.freeze({
      fillColor: options?.fillColor ?? DEFAULT_POLYGON_STYLE.fillColor,
      strokeColor: options?.strokeColor ?? DEFAULT_POLYGON_STYLE.strokeColor,
      strokeWidthPoints: options?.strokeWidthPoints ?? DEFAULT_POLYGON_STYLE.strokeWidthPoints,
    });
  },
  equals(a: ImmersiveMapPolygonStyle, b: ImmersiveMapPolygonStyle): boolean {
    return (
      a.strokeWidthPoints === b.strokeWidthPoints &&
      a.fillColor.every((v, i) => v === b.fillColor[i]) &&
      a.strokeColor.every((v, i) => v === b.strokeColor[i])
    );
  },
});

export const ImmersiveMapPolylineStyle = Object.freeze({
  make(options?: ImmersiveMapPolylineStyleOptions): ImmersiveMapPolylineStyle {
    return Object.freeze({
      color: options?.color ?? DEFAULT_POLYLINE_STYLE.color,
      widthPoints: options?.widthPoints ?? DEFAULT_POLYLINE_STYLE.widthPoints,
    });
  },
  equals(a: ImmersiveMapPolylineStyle, b: ImmersiveMapPolylineStyle): boolean {
    return a.widthPoints === b.widthPoints && a.color.every((v, i) => v === b.color[i]);
  },
});

export const ImmersiveMapPointStyle = Object.freeze({
  make(options?: ImmersiveMapPointStyleOptions): ImmersiveMapPointStyle {
    return Object.freeze({
      color: options?.color ?? DEFAULT_POINT_STYLE.color,
      radiusPoints: options?.radiusPoints ?? DEFAULT_POINT_STYLE.radiusPoints,
      strokeColor: options?.strokeColor ?? DEFAULT_POINT_STYLE.strokeColor,
      strokeWidthPoints: options?.strokeWidthPoints ?? DEFAULT_POINT_STYLE.strokeWidthPoints,
    });
  },
  equals(a: ImmersiveMapPointStyle, b: ImmersiveMapPointStyle): boolean {
    return (
      a.radiusPoints === b.radiusPoints &&
      a.strokeWidthPoints === b.strokeWidthPoints &&
      a.color.every((v, i) => v === b.color[i]) &&
      a.strokeColor.every((v, i) => v === b.strokeColor[i])
    );
  },
});

export const ImmersiveMapLayer = Object.freeze({
  make(options: ImmersiveMapLayerOptions | ImmersiveMapLayer): ImmersiveMapLayer {
    return Object.freeze({
      id: options.id ?? options.source,
      source: options.source,
      polygonStyle: ImmersiveMapPolygonStyle.make(options.polygonStyle),
      polylineStyle: ImmersiveMapPolylineStyle.make(options.polylineStyle),
      pointStyle: ImmersiveMapPointStyle.make(options.pointStyle),
      isVisible: options.isVisible ?? true,
      zoomRange: options.zoomRange ?? DEFAULT_ZOOM_RANGE,
      hidesBehindTerrain: options.hidesBehindTerrain ?? false,
    });
  },
  draws(layer: ImmersiveMapLayer, zoom: number): boolean {
    return (
      layer.isVisible && zoom >= layer.zoomRange.lowerBound && zoom <= layer.zoomRange.upperBound
    );
  },
});

export class ImmersiveMapLayersController {
  private readonly sources = new Map<string, ImmersiveMapShapesSource>();
  private orderedLayers: ImmersiveMapLayer[] = [];
  private activeEngineLayerIds = new Set<string>();
  private engine: WasmMapEngine | null = null;
  private requestFrameFn: (() => void) | null = null;

  get sourceNames(): string[] {
    return Array.from(this.sources.keys()).sort();
  }

  get layers(): readonly ImmersiveMapLayer[] {
    return this.orderedLayers;
  }

  layer(id: string): ImmersiveMapLayer | undefined {
    return this.orderedLayers.find((l) => l.id === id);
  }

  register(name: string, source: ImmersiveMapGeoJSONSource | ImmersiveMapShapesSource): void {
    if ('geoJSON' in source) {
      // Minimal inline GeoJSON object/string parsing into shapes
      const shapes = parseInlineGeoJson(source);
      if (shapes) {
        this.sources.set(name, shapes);
        this.syncToEngine();
      }
      return;
    }
    this.sources.set(name, source);
    this.syncToEngine();
  }

  unregister(name: string): void {
    if (this.sources.delete(name)) {
      this.syncToEngine();
    }
  }

  set(layers: readonly (ImmersiveMapLayer | ImmersiveMapLayerOptions)[]): void {
    this.orderedLayers = layers.map((l) => ImmersiveMapLayer.make(l));
    this.syncToEngine();
  }

  upsert(
    layers:
      | ImmersiveMapLayer
      | ImmersiveMapLayerOptions
      | readonly (ImmersiveMapLayer | ImmersiveMapLayerOptions)[],
  ): void {
    const list = Array.isArray(layers) ? layers : [layers];
    const next = [...this.orderedLayers];
    for (const item of list) {
      const built = ImmersiveMapLayer.make(item);
      const idx = next.findIndex((l) => l.id === built.id);
      if (idx >= 0) next[idx] = built;
      else next.push(built);
    }
    this.orderedLayers = next;
    this.syncToEngine();
  }

  remove(ids: string | readonly string[]): void {
    const set = new Set(Array.isArray(ids) ? ids : [ids]);
    this.orderedLayers = this.orderedLayers.filter((l) => !set.has(l.id));
    this.syncToEngine();
  }

  clear(): void {
    this.orderedLayers = [];
    this.syncToEngine();
  }

  setVisible(id: string, isVisible: boolean): void {
    this.orderedLayers = this.orderedLayers.map((l) =>
      l.id === id ? ImmersiveMapLayer.make({ ...l, isVisible }) : l,
    );
    this.syncToEngine();
  }

  /** @internal */
  _attachEngine(engine: WasmMapEngine | null, requestFrame: (() => void) | null): void {
    this.engine = engine;
    this.requestFrameFn = requestFrame;
    this.activeEngineLayerIds.clear();
    if (engine) this.syncToEngine();
  }

  private syncToEngine(): void {
    const engine = this.engine;
    if (!engine) return;

    const nextIds = new Set<string>();
    for (let zOrder = 0; zOrder < this.orderedLayers.length; zOrder++) {
      const layer = this.orderedLayers[zOrder];
      if (!layer.isVisible) continue;
      const src = this.sources.get(layer.source);
      if (!src) continue;
      nextIds.add(layer.id);

      const polys = (src.polygons ?? []).map((p, idx) => ({
        id: String(p.id ?? idx),
        exterior: p.exterior.map((c) => [c.longitude, c.latitude]),
        holes: (p.holes ?? []).map((ring) => ring.map((c) => [c.longitude, c.latitude])),
        fillRgba: p.style?.fillColor ?? layer.polygonStyle.fillColor,
        strokeRgba: p.style?.strokeColor ?? layer.polygonStyle.strokeColor,
        strokeWidthPx: p.style?.strokeWidthPoints ?? layer.polygonStyle.strokeWidthPoints,
        zOrder,
      }));
      engine.set_geojson_polygons_2d_json(layer.id, JSON.stringify(polys));

      const lines = (src.polylines ?? []).map((l, idx) => ({
        id: String(l.id ?? idx),
        points: l.coordinates.map((c) => [c.longitude, c.latitude]),
        colorRgba: l.style?.color ?? layer.polylineStyle.color,
        widthPx: l.style?.widthPoints ?? layer.polylineStyle.widthPoints,
        casingRgba: [0, 0, 0, 0],
        casingWidthPx: 0,
        zOrder,
      }));
      engine.set_polylines_2d_json(layer.id, JSON.stringify(lines));

      const circles = (src.points ?? []).map((pt, idx) => ({
        id: String(pt.id ?? idx),
        lng: pt.coordinate.longitude,
        lat: pt.coordinate.latitude,
        radiusPx: pt.style?.radiusPoints ?? layer.pointStyle.radiusPoints,
        radiusM: 0,
        fillRgba: pt.style?.color ?? layer.pointStyle.color,
        strokeRgba: pt.style?.strokeColor ?? layer.pointStyle.strokeColor,
        strokePx: pt.style?.strokeWidthPoints ?? layer.pointStyle.strokeWidthPoints,
        zOrder,
      }));
      engine.set_circles_2d_json(layer.id, JSON.stringify(circles));
    }

    for (const oldId of this.activeEngineLayerIds) {
      if (!nextIds.has(oldId)) {
        engine.remove_vector_layer_2d(oldId);
      }
    }
    this.activeEngineLayerIds = nextIds;
    this.requestFrameFn?.();
  }
}

function parseInlineGeoJson(source: ImmersiveMapGeoJSONSource): ImmersiveMapShapesSource | null {
  if (source.geoJSON instanceof URL) return null;
  let obj: unknown = source.geoJSON;
  if (typeof obj === 'string') {
    try {
      obj = JSON.parse(obj);
    } catch {
      return null;
    }
  } else if (obj instanceof Uint8Array || obj instanceof ArrayBuffer) {
    try {
      const text = new TextDecoder().decode(obj instanceof Uint8Array ? obj : new Uint8Array(obj));
      obj = JSON.parse(text);
    } catch {
      return null;
    }
  }
  const polygons: ImmersiveMapPolygon[] = [];
  const polylines: ImmersiveMapPolyline[] = [];
  const points: ImmersiveMapPoint[] = [];
  const toCoords = (ring: unknown): GeoCoordinate[] =>
    Array.isArray(ring)
      ? ring
          .filter((p): p is number[] => Array.isArray(p) && p.length >= 2)
          .map((p) => ({ longitude: p[0], latitude: p[1] }))
      : [];
  let seq = 0;
  const visitGeom = (g: Record<string, unknown> | null | undefined, id?: number): void => {
    if (!g || typeof g !== 'object') return;
    const type = g.type;
    const coords = g.coordinates as unknown;
    if (type === 'Polygon' && Array.isArray(coords) && coords.length > 0) {
      const [ext, ...holes] = coords;
      polygons.push({ id: id ?? seq++, exterior: toCoords(ext), holes: holes.map(toCoords) });
    } else if (type === 'MultiPolygon' && Array.isArray(coords)) {
      for (const poly of coords) {
        if (Array.isArray(poly) && poly.length > 0) {
          const [ext, ...holes] = poly;
          polygons.push({ id: id ?? seq++, exterior: toCoords(ext), holes: holes.map(toCoords) });
        }
      }
    } else if (type === 'LineString') {
      polylines.push({ id: id ?? seq++, coordinates: toCoords(coords) });
    } else if (type === 'MultiLineString' && Array.isArray(coords)) {
      for (const line of coords) {
        polylines.push({ id: id ?? seq++, coordinates: toCoords(line) });
      }
    } else if (type === 'Point' && Array.isArray(coords) && coords.length >= 2) {
      points.push({ id: id ?? seq++, coordinate: { longitude: Number(coords[0]), latitude: Number(coords[1]) } });
    }
  };
  const root = obj as Record<string, unknown> | null;
  if (root?.type === 'FeatureCollection' && Array.isArray(root.features)) {
    for (const f of root.features as Record<string, unknown>[]) {
      const fid = typeof f?.id === 'number' ? f.id : undefined;
      visitGeom(f?.geometry as Record<string, unknown>, fid);
    }
  } else if (root?.type === 'Feature') {
    const fid = typeof root.id === 'number' ? root.id : undefined;
    visitGeom(root.geometry as Record<string, unknown>, fid);
  } else {
    visitGeom(root);
  }
  return { identity: source.identity ?? 'inline', polygons, polylines, points };
}

// ── Scene Models (Static & Skinned GLB) ─────────────────────────────────────

export const ImmersiveMapSceneModelSource: Readonly<{
  make(url: string | URL, format?: SceneModelAssetFormat): ImmersiveMapSceneModelSource;
  glbData(bytes: ArrayBuffer | Uint8Array, cacheKey: string): ImmersiveMapSceneModelSource;
}> = Object.freeze({
  make(url: string | URL, format?: SceneModelAssetFormat): ImmersiveMapSceneModelSource {
    return Object.freeze({ url: String(url), format });
  },
  glbData(bytes: ArrayBuffer | Uint8Array, cacheKey: string): ImmersiveMapSceneModelSource {
    return Object.freeze({
      url: `memory://${cacheKey}`,
      format: 'glb' as const,
      data: bytes,
      cacheKey,
    });
  },
});

export const ImmersiveMapSceneModel: Readonly<{
  make(options: ImmersiveMapSceneModelOptions): ImmersiveMapSceneModel;
  with(
    model: ImmersiveMapSceneModel,
    values: Partial<Omit<ImmersiveMapSceneModel, 'id'>>,
  ): ImmersiveMapSceneModel;
}> = Object.freeze({
  make(options: ImmersiveMapSceneModelOptions): ImmersiveMapSceneModel {
    const source: ImmersiveMapSceneModelSource =
      typeof options.source === 'string'
        ? ImmersiveMapSceneModelSource.make(options.source)
        : options.source;
    return Object.freeze({
      id: options.id,
      source,
      coordinate: options.coordinate,
      altitudeMeters: options.altitudeMeters ?? 0,
      headingDegrees: options.headingDegrees ?? options.bearingDegrees ?? 0,
      pitchDegrees: options.pitchDegrees ?? 0,
      rollDegrees: options.rollDegrees ?? 0,
      scale: options.scale ?? 1,
      fitDiameterMeters: options.fitDiameterMeters ?? null,
      cutsIntoGround: options.cutsIntoGround ?? false,
    });
  },
  with(
    model: ImmersiveMapSceneModel,
    values: Partial<Omit<ImmersiveMapSceneModel, 'id'>>,
  ): ImmersiveMapSceneModel {
    return Object.freeze({ ...model, ...values });
  },
});

const GLB_CACHE_MAX_ENTRIES = 32;
const glbBytesCache = new Map<string, Uint8Array>();
const glbInFlight = new Map<string, Promise<Uint8Array>>();

function setGlbBytesCache(key: string, bytes: Uint8Array): void {
  if (glbBytesCache.has(key)) {
    glbBytesCache.delete(key);
  } else if (glbBytesCache.size >= GLB_CACHE_MAX_ENTRIES) {
    const oldestKey = glbBytesCache.keys().next().value;
    if (oldestKey !== undefined) glbBytesCache.delete(oldestKey);
  }
  glbBytesCache.set(key, bytes);
}

async function resolveGlbBytes(source: ImmersiveMapSceneModelSource): Promise<Uint8Array> {
  if (source.data) {
    return source.data instanceof Uint8Array ? source.data : new Uint8Array(source.data);
  }
  const key = source.cacheKey ?? source.url;
  const cached = glbBytesCache.get(key);
  if (cached) {
    setGlbBytesCache(key, cached);
    return cached;
  }
  let pending = glbInFlight.get(key);
  if (!pending) {
    pending = fetch(source.url)
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch GLB ${source.url}: HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => {
        const bytes = new Uint8Array(buf);
        setGlbBytesCache(key, bytes);
        glbInFlight.delete(key);
        return bytes;
      })
      .catch((err) => {
        glbInFlight.delete(key);
        throw err;
      });
    glbInFlight.set(key, pending);
  }
  return pending;
}

export class ImmersiveMapSceneModelsController {
  private readonly modelsById = new Map<number, ImmersiveMapSceneModel>();
  private readonly uploadedSourceKeyById = new Map<number, string>();
  private readonly jointMatricesById = new Map<number, Float32Array>();
  private engine: WasmMapEngine | null = null;
  private requestFrameFn: (() => void) | null = null;

  /** @internal */
  _attachEngine(engine: WasmMapEngine | null, requestFrame: (() => void) | null): void {
    this.engine = engine;
    this.requestFrameFn = requestFrame;
    this.uploadedSourceKeyById.clear();
    if (engine) {
      for (const m of this.modelsById.values()) {
        this.uploadOrUpdateModel(m);
      }
    }
  }

  private sourceKey(source: ImmersiveMapSceneModelSource): string {
    return source.cacheKey ?? source.url;
  }

  private uploadOrUpdateModel(model: ImmersiveMapSceneModel): void {
    const engine = this.engine;
    if (!engine) return;
    const key = this.sourceKey(model.source);
    const alreadyUploaded = this.uploadedSourceKeyById.get(model.id) === key;
    if (alreadyUploaded) {
      engine.update_scene_model(
        model.id,
        model.coordinate.longitude,
        model.coordinate.latitude,
        model.altitudeMeters,
        model.headingDegrees,
        model.pitchDegrees,
        model.rollDegrees,
        model.scale,
        true,
        this.jointMatricesById.get(model.id),
      );
      this.requestFrameFn?.();
      return;
    }

    const doUpload = (bytes: Uint8Array) => {
      if (!this.engine || this.modelsById.get(model.id)?.source !== model.source) return;
      const latest = this.modelsById.get(model.id)!;
      try {
        this.engine.set_scene_model_from_glb(
          latest.id,
          bytes,
          latest.coordinate.longitude,
          latest.coordinate.latitude,
          latest.altitudeMeters,
          latest.headingDegrees,
          latest.pitchDegrees,
          latest.rollDegrees,
          latest.scale,
          true,
        );
        this.uploadedSourceKeyById.set(latest.id, key);
        const joints = this.jointMatricesById.get(latest.id);
        if (joints) {
          this.engine.update_scene_model(
            latest.id,
            latest.coordinate.longitude,
            latest.coordinate.latitude,
            latest.altitudeMeters,
            latest.headingDegrees,
            latest.pitchDegrees,
            latest.rollDegrees,
            latest.scale,
            true,
            joints,
          );
        }
        this.requestFrameFn?.();
      } catch (err) {
        console.warn(`[map-web] scene model ${latest.id} upload failed:`, err);
      }
    };

    if (model.source.data) {
      doUpload(
        model.source.data instanceof Uint8Array
          ? model.source.data
          : new Uint8Array(model.source.data),
      );
    } else {
      void resolveGlbBytes(model.source)
        .then(doUpload)
        .catch((err) => console.warn(`[map-web] GLB load failed (${model.source.url}):`, err));
    }
  }

  add(models: ImmersiveMapSceneModel | readonly ImmersiveMapSceneModel[]): void {
    const list = Array.isArray(models) ? models : [models];
    this.upsert(list);
  }

  set(models: readonly ImmersiveMapSceneModel[]): void {
    const nextIds = new Set(models.map((m) => m.id));
    for (const id of Array.from(this.modelsById.keys())) {
      if (!nextIds.has(id)) {
        this.modelsById.delete(id);
        this.uploadedSourceKeyById.delete(id);
        this.jointMatricesById.delete(id);
        this.engine?.remove_scene_model(id);
      }
    }
    this.upsert(models);
  }

  upsert(models: readonly ImmersiveMapSceneModel[]): void {
    for (const m of models) {
      this.modelsById.set(m.id, m);
      this.uploadOrUpdateModel(m);
    }
  }

  move(id: number, coordinate: GeoCoordinate): void {
    this.setPose(id, { coordinate });
  }

  setOrientation(id: number, orientation: SceneModelOrientation, _duration = 0): void {
    this.setPose(id, orientation);
  }

  setScale(id: number, scale: number, _duration = 0): void {
    this.setPose(id, { scale });
  }

  setAltitude(id: number, meters: number, _duration = 0): void {
    this.setPose(id, { altitudeMeters: meters });
  }

  setPose(id: number, pose: SceneModelPose, _duration = 0): void {
    const existing = this.modelsById.get(id);
    if (!existing) return;
    const updated = ImmersiveMapSceneModel.with(existing, {
      coordinate: pose.coordinate ?? existing.coordinate,
      altitudeMeters: pose.altitudeMeters ?? existing.altitudeMeters,
      headingDegrees: pose.headingDegrees ?? pose.bearingDegrees ?? existing.headingDegrees,
      pitchDegrees: pose.pitchDegrees ?? existing.pitchDegrees,
      rollDegrees: pose.rollDegrees ?? existing.rollDegrees,
      scale: pose.scale ?? existing.scale,
    });
    this.modelsById.set(id, updated);
    if (this.engine && this.uploadedSourceKeyById.has(id)) {
      this.engine.update_scene_model(
        updated.id,
        updated.coordinate.longitude,
        updated.coordinate.latitude,
        updated.altitudeMeters,
        updated.headingDegrees,
        updated.pitchDegrees,
        updated.rollDegrees,
        updated.scale,
        true,
        this.jointMatricesById.get(id),
      );
      this.requestFrameFn?.();
    }
  }

  setJointMatrices(id: number | string, matrices: Float32Array): void {
    const numId = Number(id);
    this.jointMatricesById.set(numId, matrices);
    const existing = this.modelsById.get(numId);
    if (existing && this.engine && this.uploadedSourceKeyById.has(numId)) {
      this.engine.update_scene_model(
        existing.id,
        existing.coordinate.longitude,
        existing.coordinate.latitude,
        existing.altitudeMeters,
        existing.headingDegrees,
        existing.pitchDegrees,
        existing.rollDegrees,
        existing.scale,
        true,
        matrices,
      );
      this.requestFrameFn?.();
    }
  }

  clearJointMatrices(id: number | string): void {
    const numId = Number(id);
    this.jointMatricesById.delete(numId);
    const existing = this.modelsById.get(numId);
    if (existing && this.engine && this.uploadedSourceKeyById.has(numId)) {
      this.engine.update_scene_model(
        existing.id,
        existing.coordinate.longitude,
        existing.coordinate.latitude,
        existing.altitudeMeters,
        existing.headingDegrees,
        existing.pitchDegrees,
        existing.rollDegrees,
        existing.scale,
        true,
        undefined,
      );
      this.requestFrameFn?.();
    }
  }

  jointMatrices(id: number | string): Float32Array | undefined {
    return this.jointMatricesById.get(Number(id));
  }

  remove(ids: number | readonly number[]): void {
    const list = Array.isArray(ids) ? ids : [ids];
    for (const id of list) {
      this.modelsById.delete(id);
      this.uploadedSourceKeyById.delete(id);
      this.jointMatricesById.delete(id);
      this.engine?.remove_scene_model(id);
    }
    this.requestFrameFn?.();
  }

  clear(): void {
    for (const id of Array.from(this.modelsById.keys())) {
      this.engine?.remove_scene_model(id);
    }
    this.modelsById.clear();
    this.uploadedSourceKeyById.clear();
    this.jointMatricesById.clear();
    this.requestFrameFn?.();
  }

  model(id: number): ImmersiveMapSceneModel | null {
    return this.modelsById.get(id) ?? null;
  }

  models(): ImmersiveMapSceneModel[] {
    return Array.from(this.modelsById.values());
  }

  localBounds(id: number): {
    readonly min: readonly [number, number, number];
    readonly max: readonly [number, number, number];
  } | null {
    const raw = this.engine?.scene_model_local_bounds(id);
    if (!raw || raw.length < 6) return null;
    return {
      min: [raw[0], raw[1], raw[2]],
      max: [raw[3], raw[4], raw[5]],
    };
  }
}

// ── Endure 3D World + Phase 3B Controller (`map.endure`) ────────────────────

interface RawPickJson {
  kind: 'pin2d' | 'routeMvt' | 'instancedProp' | 'proceduralBuilding' | 'groundWater' | 'terrain';
  id: number;
  seed: number;
  tileKey: string;
  lng: number;
  lat: number;
  elevM: number;
  distanceM: number;
  modelId?: string;
  landmarkSlug?: string;
}

interface StoredBatchMeta {
  readonly assetId: string;
  readonly instances: readonly EndureInstanceInput[];
}

export class ImmersiveMapEndureController {
  private engine: WasmMapEngine | null = null;
  private getDpr: () => number = () => 1;
  private requestFrameFn: (() => void) | null = null;
  private onStylePresetFn: ((preset: EndureStylePreset) => Promise<void>) | null = null;

  private envState: Record<string, unknown> = {};
  private explicitContinuous = false;
  private lastReplacedIds: number[] = [];
  private readonly replacedListeners = new Set<(ids: readonly number[]) => void>();
  private readonly beforeFrameListeners = new Set<(dtSec: number, nowSec: number) => void>();
  private readonly contextLostListeners = new Set<(event: Event) => void>();
  private readonly contextRestoredListeners = new Set<(event: Event) => void>();
  private readonly buildingSpansByTile = new Map<string, readonly EndureBuildingPickSpan[]>();
  private readonly kitBuildingSpansByTile = new Map<string, readonly EndureBuildingPickSpan[]>();
  private readonly waterBodyTypesByTile = new Map<string, readonly string[]>();
  private readonly instancedBatchMeta = new Map<string, StoredBatchMeta>();
  private readonly pendingKitPalettes = new Map<string, EndureTextureSource>();
  private pendingBuildingTextures: {
    readonly palette: EndureTextureSource;
    readonly facadeAtlas: EndureTextureSource;
  } | null = null;

  /** Active GPU backend (`"webgpu"` or `"webgl2"`). */
  get backendName(): string {
    return this.engine?.backend_name() ?? 'uninitialized';
  }

  /** Whether explicit full-rate continuous rendering (e.g. active avatar animation) was requested. */
  get isContinuousRenderingRequested(): boolean {
    return this.explicitContinuous;
  }

  /** Whether ambient animated effects (water, clouds, wind, routes, user location pulse) exist. */
  get hasAmbientAnimation(): boolean {
    return (
      this.engine?.has_ambient_animation?.() ??
      this.engine?.needs_continuous_redraw() ??
      false
    );
  }

  get needsContinuousRendering(): boolean {
    return this.explicitContinuous || (this.engine?.needs_continuous_redraw() ?? false);
  }

  /** @internal */
  _attachHost(
    engine: WasmMapEngine | null,
    getDpr: () => number,
    requestFrame: (() => void) | null,
    onStylePreset: ((preset: EndureStylePreset) => Promise<void>) | null,
  ): void {
    this.engine = engine;
    this.getDpr = getDpr;
    this.requestFrameFn = requestFrame;
    this.onStylePresetFn = onStylePreset;
    if (engine && this.pendingBuildingTextures) {
      const pending = this.pendingBuildingTextures;
      this.pendingBuildingTextures = null;
      this.setProceduralBuildingTextures(pending.palette, pending.facadeAtlas);
    }
    if (engine && this.pendingKitPalettes.size > 0) {
      const queued = Array.from(this.pendingKitPalettes.entries());
      this.pendingKitPalettes.clear();
      for (const [paletteId, source] of queued) {
        this.setKitPalette(paletteId, source);
      }
    }
  }

  /** @internal */
  _fireBeforeFrame(dtSec: number, nowSec: number): void {
    for (const cb of this.beforeFrameListeners) {
      cb(dtSec, nowSec);
    }
  }

  /** @internal */
  _fireContextLost(event: Event): void {
    for (const cb of this.contextLostListeners) {
      cb(event);
    }
  }

  /** @internal */
  _fireContextRestored(event: Event): void {
    for (const cb of this.contextRestoredListeners) {
      cb(event);
    }
  }

  /** @internal */
  _pollReplacedBuildingIds(): void {
    if (!this.engine || this.replacedListeners.size === 0) return;
    const arr = this.engine.model_archive_replaced_osm_ids();
    if (
      arr.length !== this.lastReplacedIds.length ||
      arr.some((v, i) => v !== this.lastReplacedIds[i])
    ) {
      this.lastReplacedIds = Array.from(arr);
      for (const cb of this.replacedListeners) {
        cb(this.lastReplacedIds);
      }
    }
  }

  setHiddenBuildingIds(ids: Iterable<bigint | number>): void {
    const nums: number[] = [];
    for (const id of ids) {
      const n = typeof id === 'bigint' ? Number(id) : id;
      if (Number.isFinite(n) && n >= 0) nums.push(n);
    }
    this.engine?.set_hidden_building_ids(Float64Array.from(nums));
    this.requestFrameFn?.();
  }

  setProceduralCoveredTiles(tiles: Iterable<string>): void {
    const list = Array.from(tiles);
    this.engine?.set_procedural_covered_tiles(JSON.stringify(list));
    this.requestFrameFn?.();
  }

  getModelArchiveReplacedOsmIds(): number[] {
    if (!this.engine) return [];
    return Array.from(this.engine.model_archive_replaced_osm_ids());
  }

  onReplacedBuildingIdsChanged(cb: (ids: readonly number[]) => void): () => void {
    this.replacedListeners.add(cb);
    return () => {
      this.replacedListeners.delete(cb);
    };
  }

  setEnvironment(env: EndureEnvironmentConfig): void {
    const next: Record<string, unknown> = { ...this.envState };
    for (const [k, v] of Object.entries(env)) {
      if (v !== undefined) next[k] = v;
    }
    this.envState = next;
    if (this.engine) {
      this.engine.set_endure_environment_json(JSON.stringify(this.envState));
      this.requestFrameFn?.();
    }
  }

  setProceduralBuildingTextures(
    palette: EndureTextureSource,
    facadeAtlas: EndureTextureSource,
  ): boolean {
    if (!this.engine) {
      this.pendingBuildingTextures = { palette, facadeAtlas };
      return false;
    }
    this.pendingBuildingTextures = null;
    if (!palette || typeof palette !== 'object' || !facadeAtlas || typeof facadeAtlas !== 'object') {
      return false;
    }
    try {
      if ('png' in palette && 'png' in facadeAtlas) {
        this.engine.set_procedural_building_textures_png(palette.png, facadeAtlas.png);
        this.requestFrameFn?.();
        return true;
      }
      const pal = textureSourceToRgba(palette);
      const fac = textureSourceToRgba(facadeAtlas);
      if (!pal || !fac) return false;
      this.engine.set_procedural_building_textures(
        pal.rgba,
        pal.width,
        pal.height,
        fac.rgba,
        fac.width,
        fac.height,
      );
      this.requestFrameFn?.();
      return true;
    } catch (err) {
      console.warn('[map-web] setProceduralBuildingTextures failed:', err);
      return false;
    }
  }

  upsertProceduralBuildingTile(tile: EndureProceduralBuildingTileInput): void {
    if (tile.buildingSpans) {
      this.buildingSpansByTile.set(tile.key, tile.buildingSpans);
    }
    const spansJson =
      tile.buildingSpans && tile.buildingSpans.length > 0
        ? JSON.stringify(tile.buildingSpans)
        : undefined;
    this.engine?.upsert_procedural_building_tile(
      tile.key,
      tile.tileLat,
      tile.tileLng,
      tile.vertices,
      tile.opaqueIndices,
      tile.contactIndices,
      tile.byteBudgetBytes ?? 128 * 1024 * 1024,
      tile.buildingAnchors,
      spansJson,
    );
    this.requestFrameFn?.();
  }

  removeProceduralBuildingTile(key: string): void {
    this.buildingSpansByTile.delete(key);
    this.engine?.remove_procedural_building_tile(key);
    this.requestFrameFn?.();
  }

  setHighlightedBuildingSeed(seed: number): void {
    this.engine?.set_highlighted_building_seed(seed);
    this.requestFrameFn?.();
  }

  upsertGroundWaterTile(tile: EndureGroundWaterTileInput): void {
    if (tile.bodyTypes) {
      this.waterBodyTypesByTile.set(tile.key, tile.bodyTypes);
    }
    this.engine?.upsert_ground_water_tile(
      tile.key,
      tile.tileLat,
      tile.tileLng,
      tile.vertices,
      tile.indices,
    );
    this.requestFrameFn?.();
  }

  removeGroundWaterTile(key: string): void {
    this.waterBodyTypesByTile.delete(key);
    this.engine?.remove_ground_water_tile(key);
    this.requestFrameFn?.();
  }

  setDynamicWaterMesh(
    key: string,
    originLat: number,
    originLng: number,
    vertices: Float32Array,
    indices: Uint32Array,
  ): void {
    if (!this.engine) return;
    if (indices.length === 0 || vertices.length === 0) {
      this.engine.remove_ground_water_tile(key);
    } else {
      this.engine.upsert_ground_water_tile(key, originLat, originLng, vertices, indices);
    }
    this.requestFrameFn?.();
  }

  registerInstancedAsset(assetId: string, mesh: EndureInstancedAssetMesh): void {
    if (!this.engine) return;
    const tex = mesh.texture ? textureSourceToRgba(mesh.texture) : null;
    this.engine.register_instanced_mesh(
      assetId,
      mesh.vertices,
      mesh.indices,
      tex ? tex.rgba : undefined,
      tex ? tex.width : 0,
      tex ? tex.height : 0,
    );
    this.requestFrameFn?.();
  }

  setInstancedBatch(
    batchKey: string,
    assetId: string,
    instances: readonly EndureInstanceInput[],
  ): void {
    this.instancedBatchMeta.set(batchKey, { assetId, instances });
    this.engine?.set_instanced_batch_json(batchKey, assetId, JSON.stringify(instances));
    this.requestFrameFn?.();
  }

  removeInstancedBatch(batchKey: string): void {
    this.instancedBatchMeta.delete(batchKey);
    this.engine?.remove_instanced_batch(batchKey);
    this.requestFrameFn?.();
  }

  setKitPalette(paletteId: string, source: EndureTextureSource): boolean {
    if (!this.engine) {
      this.pendingKitPalettes.set(paletteId, source);
      return false;
    }
    this.pendingKitPalettes.delete(paletteId);
    if (!source || typeof source !== 'object') return false;
    try {
      if ('png' in source) {
        this.engine.set_kit_palette_png(paletteId, source.png);
        this.requestFrameFn?.();
        return true;
      }
      const extracted = textureSourceToRgba(source);
      if (!extracted) return false;
      this.engine.set_kit_palette_rgba(
        paletteId,
        extracted.rgba,
        extracted.width,
        extracted.height,
      );
      this.requestFrameFn?.();
      return true;
    } catch (err) {
      console.warn('[map-web] setKitPalette failed:', err);
      return false;
    }
  }

  registerKitModule(
    moduleKey: string,
    paletteId: string,
    mesh: EndureKitModuleMeshInput,
  ): boolean {
    if (!this.engine) return false;
    this.engine.register_kit_module(
      moduleKey,
      paletteId,
      mesh.vertices,
      mesh.stdIndices,
      mesh.nightIndices ?? new Uint32Array(0),
    );
    this.requestFrameFn?.();
    return true;
  }

  loadKitPackImmKit(packName: string, bytes: Uint8Array): number {
    if (!this.engine) return 0;
    return this.engine.load_kit_pack_immkit(packName, bytes);
  }

  hasKitPackImmKit(packName: string): boolean {
    return this.engine?.has_kit_pack_immkit(packName) ?? false;
  }

  registerKitModuleFromImmKit(
    packName: string,
    moduleId: string,
    moduleKey: string,
    paletteId: string = packName,
  ): boolean {
    if (!this.engine) return false;
    const ok = this.engine.register_kit_module_from_immkit(
      packName,
      moduleId,
      moduleKey,
      paletteId,
    );
    if (ok) this.requestFrameFn?.();
    return ok;
  }

  unloadKitPackImmKit(packName: string): void {
    this.engine?.unload_kit_pack_immkit(packName);
  }

  parseImmKitV2Header(bytes: Uint8Array): ImmKitV2Header {
    if (this.engine) {
      return JSON.parse(this.engine.parse_immkit_v2_header(bytes)) as ImmKitV2Header;
    }
    const wasm = getLoadedWasm();
    if (wasm) {
      return JSON.parse(wasm.parse_immkit_v2_header(bytes)) as ImmKitV2Header;
    }
    throw new Error('map-web engine/WASM is not initialized');
  }

  parseImmKitV2Directory(bytes: Uint8Array): ImmKitV2Directory {
    if (this.engine) {
      return JSON.parse(this.engine.parse_immkit_v2_directory(bytes)) as ImmKitV2Directory;
    }
    const wasm = getLoadedWasm();
    if (wasm) {
      return JSON.parse(wasm.parse_immkit_v2_directory(bytes)) as ImmKitV2Directory;
    }
    throw new Error('map-web engine/WASM is not initialized');
  }

  registerKitModuleImmKitV2Chunk(
    moduleKey: string,
    paletteId: string,
    vertexCount: number,
    stdIndexCount: number,
    nightIndexCount: number,
    codec: number,
    chunkBytes: Uint8Array,
  ): boolean {
    if (!this.engine) return false;
    const ok = this.engine.register_kit_module_immkit_v2_chunk(
      moduleKey,
      paletteId,
      vertexCount,
      stdIndexCount,
      nightIndexCount,
      codec,
      chunkBytes,
    );
    if (ok) this.requestFrameFn?.();
    return ok;
  }

  setKitMeshBudgetBytes(budgetBytes: number): void {
    this.engine?.set_kit_mesh_budget_bytes(Math.max(0, Math.floor(budgetBytes)));
  }

  hasKitModule(moduleKey: string): boolean {
    return this.engine?.has_kit_module(moduleKey) ?? false;
  }

  upsertKitTileInstances(tile: EndureKitTileInstancesInput): void {
    const hasSpans = Boolean(tile.buildingSpans && tile.buildingSpans.length > 0);
    if (hasSpans && tile.buildingSpans) {
      this.kitBuildingSpansByTile.set(tile.tileKey, tile.buildingSpans);
    } else {
      this.kitBuildingSpansByTile.delete(tile.tileKey);
    }
    this.engine?.upsert_kit_tile_instances(
      tile.tileKey,
      tile.tileLat,
      tile.tileLng,
      tile.instances,
      JSON.stringify(tile.ranges),
      hasSpans ? JSON.stringify(tile.buildingSpans) : undefined,
    );
    this.requestFrameFn?.();
  }

  removeKitTileInstances(tileKey: string): void {
    this.kitBuildingSpansByTile.delete(tileKey);
    this.engine?.remove_kit_tile_instances(tileKey);
    this.requestFrameFn?.();
  }

  clearKitTileInstances(): void {
    this.kitBuildingSpansByTile.clear();
    this.engine?.clear_kit_tile_instances();
    this.requestFrameFn?.();
  }

  getGpuStats(): EndureGpuStats {
    const empty: EndureGpuStats = {
      buildingAndWaterBytes: 0,
      kitPaletteBytes: 0,
      kitPaletteCount: 0,
      kitModuleBytes: 0,
      kitModuleCount: 0,
      kitTileInstanceBytes: 0,
      kitTileCount: 0,
      kitInstanceCount: 0,
      kitDrawnInstancesLastFrame: 0,
      kitModuleEvictionsTotal: 0,
      kitCpuPackBytes: 0,
      kitModuleRefcountedCount: 0,
      propsAndOtherBytes: 0,
      totalBytes: 0,
      gpuMemoryBytes: 0,
      bufferCount: 0,
      textureCount: 0,
      tileCount: 0,
      frameCount: 0,
    };
    if (!this.engine) return empty;
    try {
      const parsed = JSON.parse(this.engine.get_endure_gpu_stats_json()) as Partial<EndureGpuStats>;
      const totalBytes = parsed.totalBytes ?? 0;
      return {
        buildingAndWaterBytes: parsed.buildingAndWaterBytes ?? 0,
        kitPaletteBytes: parsed.kitPaletteBytes ?? 0,
        kitPaletteCount: parsed.kitPaletteCount ?? 0,
        kitModuleBytes: parsed.kitModuleBytes ?? 0,
        kitModuleCount: parsed.kitModuleCount ?? 0,
        kitTileInstanceBytes: parsed.kitTileInstanceBytes ?? 0,
        kitTileCount: parsed.kitTileCount ?? 0,
        kitInstanceCount: parsed.kitInstanceCount ?? 0,
        kitDrawnInstancesLastFrame: parsed.kitDrawnInstancesLastFrame ?? 0,
        kitModuleEvictionsTotal: parsed.kitModuleEvictionsTotal ?? 0,
        kitCpuPackBytes: parsed.kitCpuPackBytes ?? 0,
        kitModuleRefcountedCount: parsed.kitModuleRefcountedCount ?? 0,
        propsAndOtherBytes: parsed.propsAndOtherBytes ?? 0,
        totalBytes,
        gpuMemoryBytes: parsed.gpuMemoryBytes ?? totalBytes,
        bufferCount: parsed.bufferCount ?? 0,
        textureCount: parsed.textureCount ?? 0,
        tileCount: parsed.tileCount ?? 0,
        frameCount: parsed.frameCount ?? (this.engine.frame_count?.() ?? 0),
      };
    } catch {
      return empty;
    }
  }

  getBuildingAndWaterGpuBytes(): number {
    return this.getGpuStats().buildingAndWaterBytes;
  }

  debugGroundContactError(): EndureGroundContactReport | null {
    if (!this.engine) return null;
    try {
      return JSON.parse(
        this.engine.endure_debug_ground_contact_error_json(),
      ) as EndureGroundContactReport;
    } catch {
      return null;
    }
  }

  setWeather(weather: EndureWeatherConfig): void {
    if (weather.windSpeed !== undefined || weather.windDirectionDeg !== undefined) {
      this.setEnvironment({
        windSpeed: weather.windSpeed,
        windDirectionDeg: weather.windDirectionDeg,
        lightningFlash: weather.lightningFlash,
        cloudCover: weather.cloudCover,
      });
    }
    this.engine?.set_weather_state_json(JSON.stringify(weather));
    this.requestFrameFn?.();
  }

  setDrapedRoutes(routes: readonly EndureDrapedRoute[]): void {
    this.engine?.set_draped_routes_json(JSON.stringify(routes));
    this.requestFrameFn?.();
  }

  setOverlayVolumes(volumes: readonly EndureOverlayVolume[]): void {
    this.engine?.set_overlay_volumes_json(JSON.stringify(volumes));
    this.requestFrameFn?.();
  }

  setRasterOverlay(config: EndureRasterOverlayConfig): void {
    this.engine?.set_raster_overlay(
      config.id,
      config.urlTemplate,
      config.minZoom ?? 0,
      config.maxZoom ?? 12,
      config.opacity ?? 0.75,
      config.fadeStartZoom ?? 0,
      config.fadeEndZoom ?? 0,
      config.visible ?? true,
    );
    this.requestFrameFn?.();
  }

  removeRasterOverlay(id: string): boolean {
    const removed = this.engine?.remove_raster_overlay(id) ?? false;
    if (removed) this.requestFrameFn?.();
    return removed;
  }

  setMvtRouteOverlay(config: EndureMvtRouteOverlayConfig): void {
    this.engine?.set_mvt_route_overlay_json(JSON.stringify(config));
    this.requestFrameFn?.();
  }

  refreshMvtRouteOverlay(id: string): boolean {
    const ok = this.engine?.refresh_mvt_route_overlay(id) ?? false;
    if (ok) this.requestFrameFn?.();
    return ok;
  }

  removeMvtRouteOverlay(id: string): boolean {
    const ok = this.engine?.remove_mvt_route_overlay(id) ?? false;
    if (ok) this.requestFrameFn?.();
    return ok;
  }

  pickMvtRoutes(screenX: number, screenY: number, radiusPx = 22): EndureMvtRouteHit[] {
    if (!this.engine) return [];
    const dpr = this.getDpr();
    const raw = this.engine.pick_mvt_routes_json(screenX * dpr, screenY * dpr, radiusPx * dpr);
    try {
      const parsed = JSON.parse(raw) as EndureMvtRouteHit[];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  setUserLocation(location: EndureUserLocation): void {
    this.engine?.set_user_location(
      location.lng,
      location.lat,
      location.accuracyM ?? 0,
      location.headingDeg ?? undefined,
      location.visible,
    );
    this.requestFrameFn?.();
  }

  async setStylePreset(preset: EndureStylePreset): Promise<void> {
    if (this.onStylePresetFn) {
      await this.onStylePresetFn(preset);
    } else if (this.engine) {
      this.engine.set_endure_style_preset(preset);
      this.requestFrameFn?.();
    }
  }

  clusterPoints<TId extends number | string = number>(
    points: readonly EndureClusterInputPoint<TId>[],
    zoom: number,
    radiusPx: number = ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
    maxZoom: number = ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
  ): EndureClusterItem<TId>[] {
    return clusterPoints(points, zoom, radiusPx, maxZoom);
  }

  pick(screenX: number, screenY: number): EndurePickResult | null {
    if (!this.engine) return null;
    const dpr = this.getDpr();
    const rawJson = this.engine.pick_json(screenX * dpr, screenY * dpr);
    if (!rawJson) return null;
    let raw: RawPickJson;
    try {
      raw = JSON.parse(rawJson) as RawPickJson;
    } catch {
      return null;
    }

    switch (raw.kind) {
      case 'instancedProp': {
        const meta = this.instancedBatchMeta.get(raw.tileKey);
        let instanceIndex = 0;
        let instanceId: string | number | undefined = raw.id;
        if (meta) {
          const foundIdx = meta.instances.findIndex(
            (inst, idx) =>
              inst.id === raw.id ||
              String(inst.id) === String(raw.id) ||
              (inst.id === undefined && idx + 1 === raw.id),
          );
          if (foundIdx >= 0) {
            instanceIndex = foundIdx;
            instanceId = meta.instances[foundIdx].id;
          }
        }
        return {
          kind: 'prop',
          batchKey: raw.tileKey,
          assetId: meta?.assetId ?? raw.tileKey,
          instanceId,
          instanceIndex,
          lng: raw.lng,
          lat: raw.lat,
          elevation: raw.elevM,
          distanceMeters: raw.distanceM,
        };
      }
      case 'proceduralBuilding': {
        const isArchiveModel = typeof raw.modelId === 'string' && raw.modelId.length > 0;
        let span: EndureBuildingPickSpan | undefined;
        if (!isArchiveModel) {
          const kitSpans = this.kitBuildingSpansByTile.get(raw.tileKey);
          const procSpans = this.buildingSpansByTile.get(raw.tileKey);
          if (raw.id > 0) {
            span =
              kitSpans?.find((s) => s.osmId === raw.id) ??
              procSpans?.find((s) => s.osmId === raw.id);
          }
          if (!span && raw.seed > 0) {
            span =
              procSpans?.find((s) => Math.abs(s.seed - raw.seed) < 0.001) ??
              kitSpans?.find((s) => Math.abs(s.seed - raw.seed) < 0.001);
          }
        }
        const osmId = raw.id > 0 ? raw.id : span?.osmId;
        const modelId = raw.modelId && raw.modelId.length > 0 ? raw.modelId : undefined;
        const landmarkSlug =
          raw.landmarkSlug && raw.landmarkSlug.length > 0 ? raw.landmarkSlug : undefined;
        return {
          kind: 'building',
          tileKey: raw.tileKey,
          seed: raw.seed,
          ...(osmId !== undefined ? { osmId } : {}),
          ...(span?.name !== undefined ? { name: span.name } : {}),
          ...(span?.kind !== undefined ? { buildingKind: span.kind } : {}),
          ...(modelId !== undefined ? { modelId } : {}),
          ...(landmarkSlug !== undefined ? { landmarkSlug } : {}),
          lng: raw.lng,
          lat: raw.lat,
          elevation: raw.elevM,
          distanceMeters: raw.distanceM,
        };
      }
      case 'groundWater': {
        const types = this.waterBodyTypesByTile.get(raw.tileKey);
        return {
          kind: 'water',
          tileKey: raw.tileKey,
          bodyType: types?.[0],
          lng: raw.lng,
          lat: raw.lat,
          elevation: raw.elevM,
          distanceMeters: raw.distanceM,
        };
      }
      default:
        return {
          kind: 'ground',
          lng: raw.lng,
          lat: raw.lat,
          elevation: raw.elevM,
          distanceMeters: raw.distanceM,
        };
    }
  }

  setContinuousRendering(enabled: boolean): void {
    this.explicitContinuous = enabled;
    if (enabled) this.requestFrameFn?.();
  }

  onBeforeFrame(cb: (dtSec: number, nowSec: number) => void): () => void {
    this.beforeFrameListeners.add(cb);
    this.requestFrameFn?.();
    return () => {
      this.beforeFrameListeners.delete(cb);
    };
  }

  /** Subscribes to WebGL2 `webglcontextlost` events forwarded from the map canvas. */
  onContextLost(cb: (event: Event) => void): () => void {
    this.contextLostListeners.add(cb);
    return () => {
      this.contextLostListeners.delete(cb);
    };
  }

  /** Subscribes to WebGL2 `webglcontextrestored` events forwarded from the map canvas. */
  onContextRestored(cb: (event: Event) => void): () => void {
    this.contextRestoredListeners.add(cb);
    return () => {
      this.contextRestoredListeners.delete(cb);
    };
  }

  getGpuBytes(): number {
    return this.engine?.endure_gpu_bytes() ?? 0;
  }

  destroy(): void {
    this.beforeFrameListeners.clear();
    this.replacedListeners.clear();
    this.contextLostListeners.clear();
    this.contextRestoredListeners.clear();
    this.buildingSpansByTile.clear();
    this.kitBuildingSpansByTile.clear();
    this.waterBodyTypesByTile.clear();
    this.instancedBatchMeta.clear();
    this.pendingKitPalettes.clear();
    this.pendingBuildingTextures = null;
    this.envState = {};
    this.lastReplacedIds = [];
    this.explicitContinuous = false;
    this.getDpr = () => 1;
    this.onStylePresetFn = null;
    this.engine = null;
    this.requestFrameFn = null;
  }
}
