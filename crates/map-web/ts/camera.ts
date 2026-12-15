// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

import type {
  CameraBoundsInput,
  CameraFitBoundsOptions,
  CameraFitBoundsPadding,
  MapView,
  Vec2,
} from './types.js';

export type CameraFlightRouteStyle = 'automatic' | 'mercatorShortestPath' | 'greatCircle';
export type CameraFlightAltitudeStyle = 'direct' | 'overviewFirst';

export interface CameraFlightOptions {
  readonly duration: number;
  readonly routeStyle: CameraFlightRouteStyle;
  readonly altitudeStyle: CameraFlightAltitudeStyle;
}

export const CameraFlightOptions: Readonly<{
  readonly default: CameraFlightOptions;
  readonly make: (
    duration: number,
    routeStyle?: CameraFlightRouteStyle,
    altitudeStyle?: CameraFlightAltitudeStyle,
  ) => CameraFlightOptions;
}> = Object.freeze({
  default: Object.freeze({
    duration: 0.75,
    routeStyle: 'automatic' as const,
    altitudeStyle: 'direct' as const,
  }),
  make(
    duration: number,
    routeStyle: CameraFlightRouteStyle = 'automatic',
    altitudeStyle: CameraFlightAltitudeStyle = 'direct',
  ): CameraFlightOptions {
    const safeDuration = Number.isFinite(duration) ? Math.max(0, duration) : 0.75;
    return Object.freeze({ duration: safeDuration, routeStyle, altitudeStyle });
  },
});

export interface ImmersiveMapCameraJumpOptions {
  readonly yieldsToGestures: boolean;
}

export const ImmersiveMapCameraJumpOptions: Readonly<{
  readonly default: ImmersiveMapCameraJumpOptions;
  readonly make: (options?: Partial<ImmersiveMapCameraJumpOptions>) => ImmersiveMapCameraJumpOptions;
}> = Object.freeze({
  default: Object.freeze({ yieldsToGestures: false }),
  make(options?: Partial<ImmersiveMapCameraJumpOptions>): ImmersiveMapCameraJumpOptions {
    return Object.freeze({ yieldsToGestures: options?.yieldsToGestures ?? false });
  },
});

export interface ImmersiveMapCameraPosition {
  readonly latitudeDegrees: number;
  readonly longitudeDegrees: number;
  readonly zoom: number;
  readonly bearing: number;
  readonly pitch: number;
}

export type ImmersiveMapCameraOption = Partial<MapView> | ImmersiveMapCameraPosition;

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

export function viewFromCameraPosition(position: ImmersiveMapCameraPosition): MapView {
  return {
    center: [position.longitudeDegrees, position.latitudeDegrees],
    zoom: position.zoom,
    bearing: position.bearing * RAD_TO_DEG,
    pitch: position.pitch * RAD_TO_DEG,
  };
}

export function cameraPositionFromOption(
  option: ImmersiveMapCameraOption,
  current: ImmersiveMapCameraPosition = ImmersiveMapCameraPosition.default,
): ImmersiveMapCameraPosition {
  if ('latitudeDegrees' in option) return option;
  return {
    longitudeDegrees: option.center?.[0] ?? current.longitudeDegrees,
    latitudeDegrees: option.center?.[1] ?? current.latitudeDegrees,
    zoom: option.zoom ?? current.zoom,
    bearing: option.bearing !== undefined ? option.bearing * DEG_TO_RAD : current.bearing,
    pitch: option.pitch !== undefined ? option.pitch * DEG_TO_RAD : current.pitch,
  };
}

function latToMercatorY(latDeg: number): number {
  const clamped = Math.max(-85.05112878, Math.min(85.05112878, latDeg));
  const sin = Math.sin((clamped * Math.PI) / 180);
  return 0.5 - Math.log((1 + sin) / (1 - sin)) / (4 * Math.PI);
}

function mercatorYToLat(y: number): number {
  const n = Math.PI - 2 * Math.PI * Math.max(0, Math.min(1, y));
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

export function normalizePadding(
  padding?: number | CameraFitBoundsPadding,
): { top: number; left: number; bottom: number; right: number } {
  if (typeof padding === 'number') {
    const p = Number.isFinite(padding) ? Math.max(0, padding) : 0;
    return { top: p, left: p, bottom: p, right: p };
  }
  return {
    top: Math.max(0, padding?.top ?? 0),
    left: Math.max(0, padding?.left ?? 0),
    bottom: Math.max(0, padding?.bottom ?? 0),
    right: Math.max(0, padding?.right ?? 0),
  };
}

export function computeFitBoundsCameraPosition(
  bounds: CameraBoundsInput,
  viewportSize: Vec2,
  _globeRadiusScale: number,
  options?: {
    readonly padding?: number | CameraFitBoundsPadding;
    readonly maxZoom?: number;
    readonly bearing?: number;
    readonly pitch?: number;
  },
): ImmersiveMapCameraPosition | null {
  const w = viewportSize[0];
  const h = viewportSize[1];
  const pad = normalizePadding(options?.padding);
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  if (innerW <= 0 || innerH <= 0) return null;

  const swX = (bounds.west + 180) / 360;
  const neX = (bounds.east + 180) / 360;
  const dx = bounds.west <= bounds.east ? Math.abs(neX - swX) : (bounds.east + 360 - bounds.west) / 360;
  const swY = latToMercatorY(bounds.south);
  const neY = latToMercatorY(bounds.north);
  const dy = Math.abs(swY - neY);

  const maxZoom = options?.maxZoom ?? 18;
  let zoom = maxZoom;
  if (dx > 1e-12 || dy > 1e-12) {
    const zx = dx > 1e-12 ? Math.log2(innerW / (512 * dx)) : maxZoom;
    const zy = dy > 1e-12 ? Math.log2(innerH / (512 * dy)) : maxZoom;
    zoom = Math.max(0, Math.min(maxZoom, Math.min(zx, zy)));
  }

  const worldPx = 512 * Math.pow(2, zoom);
  const cx = (swX + dx * 0.5 + (pad.right - pad.left) * 0.5 / worldPx + 1) % 1;
  const cy = Math.max(0, Math.min(1, (swY + neY) * 0.5 + ((pad.bottom - pad.top) * 0.5) / worldPx));

  return ImmersiveMapCameraPosition.make(
    mercatorYToLat(cy),
    cx * 360 - 180,
    zoom,
    options?.bearing ?? 0,
    options?.pitch ?? 0,
  );
}

export const ImmersiveMapCameraPosition: Readonly<{
  readonly default: ImmersiveMapCameraPosition;
  readonly cityZoom: 11;
  readonly make: (
    latitudeDegrees: number,
    longitudeDegrees: number,
    zoom: number,
    bearing?: number,
    pitch?: number,
  ) => ImmersiveMapCameraPosition;
  readonly fitting: (
    bounds: CameraBoundsInput,
    viewportSize: Vec2,
    globeRadiusScale: number,
    options?: {
      readonly padding?: number | CameraFitBoundsPadding;
      readonly maxZoom?: number;
      readonly bearing?: number;
      readonly pitch?: number;
    },
  ) => ImmersiveMapCameraPosition | null;
}> = Object.freeze({
  default: Object.freeze({
    latitudeDegrees: 55.751244,
    longitudeDegrees: 37.618423,
    zoom: 12,
    bearing: 0,
    pitch: 0,
  }),
  cityZoom: 11 as const,
  make(
    latitudeDegrees: number,
    longitudeDegrees: number,
    zoom: number,
    bearing = 0,
    pitch = 0,
  ): ImmersiveMapCameraPosition {
    return Object.freeze({
      latitudeDegrees,
      longitudeDegrees,
      zoom,
      bearing,
      pitch,
    });
  },
  fitting: computeFitBoundsCameraPosition,
});

export class ImmersiveMapCameraAngleLimits {
  readonly minimum: number;
  readonly maximum: number;
  constructor(minimum: number, maximum: number) {
    this.minimum = Math.min(minimum, maximum);
    this.maximum = Math.max(minimum, maximum);
  }
  clamped(value: number): number {
    return Math.max(this.minimum, Math.min(this.maximum, value));
  }
}

export class ImmersiveMapCameraBearingLimits {
  readonly maximumAbsoluteBearing: number;
  constructor(maximumAbsoluteBearing: number) {
    this.maximumAbsoluteBearing = Math.min(Math.PI, Math.max(0, maximumAbsoluteBearing));
  }
  get minimum(): number {
    return -this.maximumAbsoluteBearing;
  }
  get maximum(): number {
    return this.maximumAbsoluteBearing;
  }
  clamped(bearing: number): number {
    const n = normalizedBearing(bearing);
    return Math.max(this.minimum, Math.min(this.maximum, n));
  }
}

export function normalizedBearing(bearing: number): number {
  let b = ((bearing + Math.PI) % (2 * Math.PI));
  if (b < 0) b += 2 * Math.PI;
  return b - Math.PI;
}

export class ImmersiveMapCameraSnapshot {
  readonly position: ImmersiveMapCameraPosition;
  readonly bearingLimits: ImmersiveMapCameraBearingLimits;
  readonly pitchLimits: ImmersiveMapCameraAngleLimits;
  readonly isSphericalSurfaceActive: boolean;
  readonly planningZoom: number;

  constructor(
    position: ImmersiveMapCameraPosition,
    bearingLimits: ImmersiveMapCameraBearingLimits,
    pitchLimits: ImmersiveMapCameraAngleLimits,
    isSphericalSurfaceActive: boolean,
    planningZoom?: number | null,
  ) {
    this.position = position;
    this.bearingLimits = bearingLimits;
    this.pitchLimits = pitchLimits;
    this.isSphericalSurfaceActive = isSphericalSurfaceActive;
    this.planningZoom = planningZoom ?? position.zoom;
  }

  clampedPosition(position: ImmersiveMapCameraPosition): ImmersiveMapCameraPosition {
    return ImmersiveMapCameraPosition.make(
      position.latitudeDegrees,
      position.longitudeDegrees,
      position.zoom,
      this.bearingLimits.clamped(position.bearing),
      this.pitchLimits.clamped(position.pitch),
    );
  }

  equals(other: ImmersiveMapCameraSnapshot): boolean {
    return (
      this.position.latitudeDegrees === other.position.latitudeDegrees &&
      this.position.longitudeDegrees === other.position.longitudeDegrees &&
      this.position.zoom === other.position.zoom &&
      this.position.bearing === other.position.bearing &&
      this.position.pitch === other.position.pitch &&
      this.isSphericalSurfaceActive === other.isSphericalSurfaceActive
    );
  }
}

export type CameraCompletion = (finished: boolean) => void;

export interface CameraProjectionHost {
  readonly project: (coord: {
    readonly lng: number;
    readonly lat: number;
  }) => { readonly x: number; readonly y: number } | null;
  readonly projectAtAltitude: (
    coord: {
      readonly lng: number;
      readonly lat: number;
    },
    altitudeMeters: number,
  ) => { readonly x: number; readonly y: number } | null;
  readonly unproject: (point: {
    readonly x: number;
    readonly y: number;
  }) => { readonly lng: number; readonly lat: number } | null;
}

export interface CameraRuntimeHost {
  readonly jump: (
    position: ImmersiveMapCameraPosition,
    options: ImmersiveMapCameraJumpOptions,
  ) => void;
  readonly fly: (
    position: ImmersiveMapCameraPosition,
    options: CameraFlightOptions,
    completion: CameraCompletion | null,
  ) => void;
  readonly cancelFlight: () => void;
  readonly fitBounds: (
    bounds: CameraBoundsInput,
    options: CameraFitBoundsOptions,
    completion: CameraCompletion | null,
  ) => void;
  readonly getView: () => MapView;
}

/**
 * Public camera controller (`map.camera`) with exact drop-in parity with
 * `@artembobkin/immersive-map`'s `ImmersiveMapCameraController`.
 */
export class ImmersiveMapCameraController {
  private currentPosition: ImmersiveMapCameraPosition | null = null;
  private currentSnapshot: ImmersiveMapCameraSnapshot | null = null;
  private runtimeHost: CameraRuntimeHost | null = null;
  private projectionHost: CameraProjectionHost | null = null;
  private readonly userInteractionObservers = new Map<symbol, () => void>();
  private readonly cameraSnapshotObservers = new Map<
    symbol,
    (snapshot: ImmersiveMapCameraSnapshot) => void
  >();

  onMapBackgroundTap: (() => void) | null = null;
  onUserInteractionBegan: (() => void) | null = null;
  onCameraPositionChanged: ((position: ImmersiveMapCameraPosition) => void) | null = null;
  onCameraSnapshotChanged: ((snapshot: ImmersiveMapCameraSnapshot) => void) | null = null;

  /** Live `MapView` (`center`, `zoom`, `bearing`, `pitch`). */
  get view(): MapView {
    if (this.runtimeHost) return this.runtimeHost.getView();
    return viewFromCameraPosition(this.currentPosition ?? ImmersiveMapCameraPosition.default);
  }

  jump(
    position: ImmersiveMapCameraPosition,
    options?: Partial<ImmersiveMapCameraJumpOptions>,
  ): void {
    this.currentPosition = position;
    this.runtimeHost?.jump(position, ImmersiveMapCameraJumpOptions.make(options));
  }

  fly(
    position: ImmersiveMapCameraPosition,
    options: CameraFlightOptions = CameraFlightOptions.default,
    completion: CameraCompletion | null = null,
  ): void {
    this.runtimeHost?.fly(position, options, completion);
  }

  cancelFlight(): void {
    this.runtimeHost?.cancelFlight();
  }

  fitBounds(
    bounds: CameraBoundsInput,
    options: CameraFitBoundsOptions = {},
    completion: CameraCompletion | null = null,
  ): void {
    this.runtimeHost?.fitBounds(bounds, options, completion);
  }

  project(coord: {
    readonly lng: number;
    readonly lat: number;
  }): { readonly x: number; readonly y: number } | null {
    return this.projectionHost?.project(coord) ?? null;
  }

  projectAtAltitude(
    coord: {
      readonly lng: number;
      readonly lat: number;
    },
    altitudeMeters: number,
  ): { readonly x: number; readonly y: number } | null {
    return this.projectionHost?.projectAtAltitude(coord, altitudeMeters) ?? null;
  }

  unproject(point: {
    readonly x: number;
    readonly y: number;
  }): { readonly lng: number; readonly lat: number } | null {
    return this.projectionHost?.unproject(point) ?? null;
  }

  currentCameraPosition(): ImmersiveMapCameraPosition | null {
    return this.currentPosition;
  }

  currentCameraSnapshot(): ImmersiveMapCameraSnapshot | null {
    return this.currentSnapshot;
  }

  addUserInteractionObserver(observer: () => void): symbol {
    const token = Symbol('userInteraction');
    this.userInteractionObservers.set(token, observer);
    return token;
  }

  removeUserInteractionObserver(token: symbol): void {
    this.userInteractionObservers.delete(token);
  }

  addCameraSnapshotObserver(observer: (snapshot: ImmersiveMapCameraSnapshot) => void): symbol {
    const token = Symbol('cameraSnapshot');
    this.cameraSnapshotObservers.set(token, observer);
    return token;
  }

  removeCameraSnapshotObserver(token: symbol): void {
    this.cameraSnapshotObservers.delete(token);
  }

  /** @internal */
  _attachHost(runtime: CameraRuntimeHost | null, projection: CameraProjectionHost | null): void {
    this.runtimeHost = runtime;
    this.projectionHost = projection;
  }

  /** @internal */
  _notifyPosition(position: ImmersiveMapCameraPosition, isSpherical: boolean): void {
    const prev = this.currentPosition;
    this.currentPosition = position;
    const snap = new ImmersiveMapCameraSnapshot(
      position,
      new ImmersiveMapCameraBearingLimits(Math.PI),
      new ImmersiveMapCameraAngleLimits(0, 1.48),
      isSpherical,
      position.zoom,
    );
    const changed = !this.currentSnapshot || !this.currentSnapshot.equals(snap);
    this.currentSnapshot = snap;
    if (
      changed ||
      !prev ||
      prev.latitudeDegrees !== position.latitudeDegrees ||
      prev.longitudeDegrees !== position.longitudeDegrees ||
      prev.zoom !== position.zoom ||
      prev.bearing !== position.bearing ||
      prev.pitch !== position.pitch
    ) {
      this.onCameraPositionChanged?.(position);
      this.onCameraSnapshotChanged?.(snap);
      for (const obs of this.cameraSnapshotObservers.values()) {
        obs(snap);
      }
    }
  }

  /** @internal */
  _notifyUserInteractionBegan(): void {
    this.onUserInteractionBegan?.();
    for (const obs of this.userInteractionObservers.values()) {
      obs();
    }
  }

  /** @internal */
  _notifyBackgroundTap(): void {
    this.onMapBackgroundTap?.();
  }
}
