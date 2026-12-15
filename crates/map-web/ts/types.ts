// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

/** Normalized RGBA colour tuple in `[0, 1]`. */
export type Rgba = readonly [number, number, number, number];

/** 3D vector `[x, y, z]`. */
export type Vector3 = readonly [number, number, number];

/** 2D vector `[x, y]`. */
export type Vec2 = readonly [number, number];

/** Geographic coordinate in WGS84 degrees. */
export interface GeoCoordinate {
  readonly latitude: number;
  readonly longitude: number;
}

export function geoCoordinate(latitude: number, longitude: number): GeoCoordinate {
  return { latitude, longitude };
}

/** Closed numeric range `[lowerBound, upperBound]`. */
export interface ClosedRange {
  readonly lowerBound: number;
  readonly upperBound: number;
}

/** Built-in Endure basemap visual presets matching `ImmersiveMapCore::EndureStylePreset`. */
export type EndureStylePreset = 'light' | 'dark' | 'ancient-light' | 'ancient-dark';

/** GPU backend preference for `ImmersiveMap.create(...)` and `?backend=...` URL queries. */
export type ImmersiveMapBackend = 'auto' | 'webgpu' | 'webgl2';

/** How a terrain tile pixel encodes elevation in metres. */
export type GroundReliefEncoding = 'terrarium' | 'mapbox';

export const groundReliefEncodings: readonly GroundReliefEncoding[] = ['terrarium', 'mapbox'];

/** Geographic bounding box in degrees for `map.camera.fitBounds(...)`. */
export interface CameraBoundsInput {
  readonly south: number;
  readonly west: number;
  readonly north: number;
  readonly east: number;
}

/** Per-edge viewport inset in CSS pixels (drawer-aware asymmetric padding). */
export interface CameraFitBoundsPadding {
  readonly top?: number;
  readonly left?: number;
  readonly bottom?: number;
  readonly right?: number;
}

/** Options for `map.camera.fitBounds(bounds, options)`. */
export interface CameraFitBoundsOptions {
  readonly padding?: number | CameraFitBoundsPadding;
  readonly maxZoom?: number;
  readonly bearing?: number;
  readonly pitch?: number;
  readonly duration?: number;
}

/** Where the camera is: `[longitude, latitude]`, zoom, and degrees of bearing and pitch. */
export interface MapView {
  readonly center: readonly [longitude: number, latitude: number];
  readonly zoom: number;
  /** Degrees from north, clockwise as the map turns. */
  readonly bearing: number;
  /** Degrees from straight down. */
  readonly pitch: number;
}

/** One drawn frame, as `ImmersiveMap.onFrame` reports it. */
export interface FrameEvent {
  readonly frameNumber: number;
  readonly cpuMilliseconds: number;
  readonly gpuMilliseconds: number | undefined;
  readonly draws: number;
  readonly visibleTiles: number;
  readonly renderedTiles: number;
  readonly loadingTiles: number;
  readonly pendingTerrainTiles: number;
  readonly pendingLayerMeshes: number;
  readonly pendingSceneModelMeshes: number;
  readonly drawnAppLayers: number;
  readonly drawnTileGridTiles: number;
  readonly transition: number;
  readonly hasPendingWork: boolean;
  /** Active GPU backend (`"webgpu"` or `"webgl2"`). */
  readonly backend?: string;
}

/** Screen point in CSS pixels of the map's canvas, origin top-left. */
export interface ImmersiveMapScreenPoint {
  readonly x: number;
  readonly y: number;
}

/** Event fired by `map.onLongPress(cb)` on 500ms touch hold or unclaimed secondary click. */
export interface ImmersiveMapLongPressEvent {
  readonly coordinate: {
    readonly lng: number;
    readonly lat: number;
  };
  readonly point: {
    readonly x: number;
    readonly y: number;
  };
}

// ── Pins ────────────────────────────────────────────────────────────────────

export type PinImage =
  | ImageBitmap
  | HTMLImageElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | ImageData
  | SVGImageElement
  | VideoFrame;

export type PinImageSource =
  | { readonly kind: 'image'; readonly image: PinImage }
  | { readonly kind: 'remote'; readonly url: string; readonly placeholder: PinImage | null };

export type PinClusterPolicy = 'none' | 'event';

export interface PinCountBadge {
  readonly count: number;
}

export interface ImmersiveMapPin {
  readonly id: number;
  readonly coordinate: GeoCoordinate;
  readonly imageSource: PinImageSource;
  readonly image: PinImage | null;
  readonly countBadge: PinCountBadge | null;
  readonly borderColor: Rgba | null;
  readonly screenSizeScale: number;
  readonly isSelected: boolean;
  readonly drawPriority: number;
  readonly clusterPolicy: PinClusterPolicy;
}

export interface ImmersiveMapPinOptions {
  readonly id: number;
  readonly coordinate: GeoCoordinate;
  readonly image: PinImageSource | PinImage;
  readonly countBadge?: PinCountBadge | null;
  readonly borderColor?: Rgba | null;
  readonly screenSizeScale?: number;
  readonly isSelected?: boolean;
  readonly drawPriority?: number;
  readonly clusterPolicy?: PinClusterPolicy;
}

export interface ImmersiveMapPinTapEvent {
  readonly pin: ImmersiveMapPin;
  readonly screenPoint: ImmersiveMapScreenPoint;
}

// ── Vector Layers ───────────────────────────────────────────────────────────

export interface ImmersiveMapPolygonStyle {
  readonly fillColor: Rgba;
  readonly strokeColor: Rgba;
  readonly strokeWidthPoints: number;
}

export interface ImmersiveMapPolygonStyleOptions {
  readonly fillColor?: Rgba | undefined;
  readonly strokeColor?: Rgba | undefined;
  readonly strokeWidthPoints?: number | undefined;
}

export interface ImmersiveMapPolylineStyle {
  readonly color: Rgba;
  readonly widthPoints: number;
}

export interface ImmersiveMapPolylineStyleOptions {
  readonly color?: Rgba | undefined;
  readonly widthPoints?: number | undefined;
}

export interface ImmersiveMapPointStyle {
  readonly color: Rgba;
  readonly radiusPoints: number;
  readonly strokeColor: Rgba;
  readonly strokeWidthPoints: number;
}

export interface ImmersiveMapPointStyleOptions {
  readonly color?: Rgba | undefined;
  readonly radiusPoints?: number | undefined;
  readonly strokeColor?: Rgba | undefined;
  readonly strokeWidthPoints?: number | undefined;
}

export interface ImmersiveMapPolygon {
  readonly id?: number | undefined;
  readonly exterior: readonly GeoCoordinate[];
  readonly holes?: readonly (readonly GeoCoordinate[])[] | undefined;
  readonly style?: ImmersiveMapPolygonStyleOptions | undefined;
}

export interface ImmersiveMapPolyline {
  readonly id?: number | undefined;
  readonly coordinates: readonly GeoCoordinate[];
  readonly style?: ImmersiveMapPolylineStyleOptions | undefined;
}

export interface ImmersiveMapPoint {
  readonly id?: number | undefined;
  readonly coordinate: GeoCoordinate;
  readonly style?: ImmersiveMapPointStyleOptions | undefined;
}

export interface ImmersiveMapLayer {
  readonly id: string;
  readonly source: string;
  readonly polygonStyle: ImmersiveMapPolygonStyle;
  readonly polylineStyle: ImmersiveMapPolylineStyle;
  readonly pointStyle: ImmersiveMapPointStyle;
  readonly isVisible: boolean;
  readonly zoomRange: ClosedRange;
  readonly hidesBehindTerrain: boolean;
}

export interface ImmersiveMapLayerOptions {
  readonly id?: string | undefined;
  readonly source: string;
  readonly polygonStyle?: ImmersiveMapPolygonStyleOptions | undefined;
  readonly polylineStyle?: ImmersiveMapPolylineStyleOptions | undefined;
  readonly pointStyle?: ImmersiveMapPointStyleOptions | undefined;
  readonly isVisible?: boolean | undefined;
  readonly zoomRange?: ClosedRange | undefined;
  readonly hidesBehindTerrain?: boolean | undefined;
}

export type ImmersiveMapGeoJSONSource =
  | { readonly geoJSON: URL; readonly identity?: string | undefined }
  | { readonly geoJSON: string | Uint8Array | ArrayBuffer | object; readonly identity: string };

export interface ImmersiveMapShapesSource {
  readonly identity: string;
  readonly polygons?: readonly ImmersiveMapPolygon[] | undefined;
  readonly polylines?: readonly ImmersiveMapPolyline[] | undefined;
  readonly points?: readonly ImmersiveMapPoint[] | undefined;
}

export interface ImmersiveMapLayerTapEvent {
  readonly layer: ImmersiveMapLayer;
  readonly shapeID: number;
  readonly coordinate: GeoCoordinate;
  readonly screenPoint: ImmersiveMapScreenPoint;
}

// ── Scene Models ────────────────────────────────────────────────────────────

export type SceneModelAssetFormat = 'gltf' | 'glb' | 'obj';

export interface ImmersiveMapSceneModelSource {
  readonly url: string;
  readonly format?: SceneModelAssetFormat;
  readonly data?: ArrayBuffer | Uint8Array;
  readonly cacheKey?: string;
}

export interface ImmersiveMapSceneModel {
  readonly id: number;
  readonly source: ImmersiveMapSceneModelSource;
  readonly coordinate: GeoCoordinate;
  readonly altitudeMeters: number;
  readonly headingDegrees: number;
  readonly pitchDegrees: number;
  readonly rollDegrees: number;
  readonly scale: number;
  readonly fitDiameterMeters: number | null;
  readonly cutsIntoGround: boolean;
}

export interface ImmersiveMapSceneModelOptions {
  readonly id: number;
  readonly source: ImmersiveMapSceneModelSource | string;
  readonly coordinate: GeoCoordinate;
  readonly altitudeMeters?: number;
  readonly headingDegrees?: number;
  readonly bearingDegrees?: number;
  readonly pitchDegrees?: number;
  readonly rollDegrees?: number;
  readonly scale?: number;
  readonly fitDiameterMeters?: number | null;
  readonly cutsIntoGround?: boolean;
}

export interface SceneModelOrientation {
  readonly headingDegrees?: number;
  readonly bearingDegrees?: number;
  readonly pitchDegrees?: number;
  readonly rollDegrees?: number;
}

export interface SceneModelPose extends SceneModelOrientation {
  readonly coordinate?: GeoCoordinate;
  readonly altitudeMeters?: number;
  readonly scale?: number;
}

export interface ImmersiveMapSceneModelTapEvent {
  readonly model: ImmersiveMapSceneModel;
  readonly coordinate: GeoCoordinate;
  readonly screenPoint: ImmersiveMapScreenPoint;
}

// ── Endure World & 2D Overlay Types ─────────────────────────────────────────

export const ENDURE_ENVIRONMENT_UNIFORM_BYTES = 160;
export const ENDURE_DEFAULT_CULL_DISTANCE_METERS = 600;
export const ENDURE_DEFAULT_CLUSTER_RADIUS_PX = 50;
export const ENDURE_DEFAULT_CLUSTER_MAX_ZOOM = 14;
export const ENDURE_CLUSTER_OUTPUT_STRIDE = 7;
export const ENDURE_MAX_RASTER_LRU_TILES = 96;
export const ENDURE_MAX_MVT_LRU_TILES = 128;

export type EndureTextureSource =
  | ImageBitmap
  | HTMLCanvasElement
  | { readonly rgba: Uint8Array; readonly width: number; readonly height: number }
  | { readonly png: Uint8Array };

export interface EndureAvatarCutout {
  readonly screenX: number;
  readonly screenY: number;
  readonly ndcDepth: number;
  readonly radiusPx: number;
}

export interface EndureEnvironmentConfig {
  readonly sunDirection?: readonly [number, number, number];
  readonly sunAzimuthDeg?: number;
  readonly sunAltitudeDeg?: number;
  readonly sunColor?: readonly [number, number, number];
  readonly sunIntensity?: number;
  readonly ambientColor?: readonly [number, number, number];
  readonly ambientIntensity?: number;
  readonly night?: number;
  readonly dusk?: number;
  readonly localHour?: number;
  readonly fogColor?: readonly [number, number, number];
  readonly fogNearMeters?: number;
  readonly fogFarMeters?: number;
  readonly skyColor?: readonly [number, number, number];
  readonly horizonColor?: readonly [number, number, number];
  readonly snowDepth?: number;
  readonly wetness?: number;
  readonly bloomStrength?: number;
  readonly bloomThreshold?: number;
  readonly ssaoStrength?: number;
  readonly ssaoRadiusPx?: number;
  readonly lightningFlash?: number;
  readonly avatarCutout?: EndureAvatarCutout | null;
  readonly iceCover?: number;
  readonly riverIceCover?: number;
  readonly seaIceCover?: number;
  readonly iceThickness?: number;
  readonly windSpeed?: number;
  readonly windDirectionDeg?: number;
  readonly windVec?: readonly [number, number];
  readonly swellHeight?: number;
  readonly rainIntensity?: number;
  readonly cloudCover?: number;
  readonly syncEngineLighting?: boolean;
}

export interface EndureBuildingPickSpan {
  readonly seed: number;
  readonly osmId?: number;
  readonly name?: string;
  readonly kind?: string;
  readonly minX: number;
  readonly minY: number;
  readonly minZ: number;
  readonly maxX: number;
  readonly maxY: number;
  readonly maxZ: number;
  readonly centerLng?: number;
  readonly centerLat?: number;
  readonly heightMeters?: number;
}

export interface EndureProceduralBuildingTileInput {
  readonly key: string;
  readonly z: number;
  readonly x: number;
  readonly y: number;
  readonly tileLat: number;
  readonly tileLng: number;
  readonly vertices: Float32Array;
  readonly opaqueIndices: Uint32Array;
  readonly contactIndices: Uint32Array;
  /** Optional per-building footprint anchors (`6 floats` per building: `[centroidEastM, centroidNorthM, minEastM, minNorthM, maxEastM, maxNorthM]`) for GPU terrain relief lifts. */
  readonly buildingAnchors?: Float32Array;
  readonly buildingSpans?: readonly EndureBuildingPickSpan[];
  readonly byteBudgetBytes?: number;
}

export interface EndureGroundWaterTileInput {
  readonly key: string;
  readonly tileLat: number;
  readonly tileLng: number;
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
  readonly bodyTypes?: readonly string[];
}

export interface EndureInstancedAssetMesh {
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
  readonly texture?: EndureTextureSource;
  readonly boundingRadiusMeters?: number;
  readonly maxDrawDistanceMeters?: number;
}

export interface EndureKitModuleMeshInput {
  readonly vertices: Float32Array;
  readonly stdIndices: Uint32Array;
  readonly nightIndices?: Uint32Array;
}

export interface EndureKitTileRange {
  readonly moduleKey: string;
  readonly firstInstance: number;
  readonly instanceCount: number;
}

export interface EndureKitTileInstancesInput {
  readonly tileKey: string;
  readonly tileLat: number;
  readonly tileLng: number;
  readonly instances: Float32Array;
  readonly ranges: readonly EndureKitTileRange[];
  readonly buildingSpans?: readonly EndureBuildingPickSpan[];
}

export interface ImmKitV2Header {
  readonly version: number;
  readonly moduleCount: number;
  readonly dirCodec: number;
  readonly dirOffset: number;
  readonly dirCompressedBytes: number;
  readonly dirUncompressedBytes: number;
  readonly dirEndOffset: number;
}

export interface ImmKitV2DirEntry {
  readonly offset: number;
  readonly compressedBytes: number;
  readonly uncompressedBytes: number;
  readonly vertexCount: number;
  readonly stdIndexCount: number;
  readonly nightIndexCount: number;
  readonly codec: number;
}

export interface ImmKitV2Directory {
  readonly version: number;
  readonly moduleCount: number;
  readonly dirEndOffset: number;
  readonly entries: Readonly<Record<string, ImmKitV2DirEntry>>;
}

export type RenderDemandTier = 'full' | 'ambient20fps' | 'paused';

export interface EndureGpuStats {
  readonly buildingAndWaterBytes: number;
  readonly kitPaletteBytes: number;
  readonly kitPaletteCount: number;
  readonly kitModuleBytes: number;
  readonly kitModuleCount: number;
  readonly kitTileInstanceBytes: number;
  readonly kitTileCount: number;
  readonly kitInstanceCount: number;
  readonly kitDrawnInstancesLastFrame: number;
  readonly kitModuleEvictionsTotal: number;
  readonly kitCpuPackBytes: number;
  readonly kitModuleRefcountedCount: number;
  readonly propsAndOtherBytes: number;
  readonly totalBytes: number;
  readonly gpuMemoryBytes: number;
  readonly bufferCount: number;
  readonly textureCount: number;
  readonly tileCount: number;
  readonly frameCount: number;
}

export type EndureInstanceCategory = 'prop' | 'tree' | 'kit' | 'landmark';

export interface EndureInstanceInput {
  readonly id?: string | number;
  readonly lng: number;
  readonly lat: number;
  readonly altitudeMeters?: number;
  readonly yawDeg?: number;
  readonly pitchDeg?: number;
  readonly rollDeg?: number;
  readonly scale?: number | readonly [number, number, number];
  readonly tint?: readonly [number, number, number];
  readonly nightLit?: boolean;
  readonly landmark?: boolean;
  readonly mirrored?: boolean;
  readonly highlighted?: boolean;
  readonly windEnabled?: boolean;
  readonly castsShadow?: boolean;
  readonly category?: EndureInstanceCategory;
  readonly maxDistanceMeters?: number;
  readonly radiusMeters?: number;
  /** When `true`, `altitudeMeters` is an offset above the active displacement terrain surface. */
  readonly relativeToGround?: boolean;
  /** When `true` (with `relativeToGround`), clamps sampled terrain height to `>= 0.0 m`. */
  readonly clampSeaLevel?: boolean;
}

export interface EndureGroundContactSample {
  readonly kind: 'building' | 'prop';
  readonly key: string;
  readonly index: number;
  readonly displacementTile: readonly [number, number, number] | null;
  readonly objectBaseM: number;
  readonly drawnGroundM: number;
  readonly errorM: number;
  readonly floatingGapM: number;
}

export interface EndureGroundContactReport {
  readonly buildingCount: number;
  readonly propCount: number;
  readonly maxBuildingErrorM: number;
  readonly maxBuildingFloatingGapM: number;
  readonly maxPropErrorM: number;
  readonly maxErrorM: number;
  readonly samples: readonly EndureGroundContactSample[];
}

export type EndureWeatherSpecies =
  | 'none'
  | 'rain'
  | 'snow'
  | 'hail'
  | 'sleet'
  | 'dust'
  | 'smoke';

export interface EndureLightningBolt {
  readonly segments: readonly {
    readonly from: readonly [number, number, number];
    readonly to: readonly [number, number, number];
    readonly intensity?: number;
  }[];
}

export interface EndureWeatherConfig {
  readonly species?: EndureWeatherSpecies;
  readonly intensity?: number;
  readonly cloudCover?: number;
  readonly cloudAltitudeMeters?: number;
  readonly windSpeed?: number;
  readonly windDirectionDeg?: number;
  readonly lightningFlash?: number;
  readonly lightningBolts?: readonly EndureLightningBolt[];
  readonly particleCount?: number;
}

export interface EndureDrapedRoutePoint {
  readonly lng: number;
  readonly lat: number;
  readonly altitudeOffsetMeters?: number;
  readonly color?: readonly [number, number, number, number];
}

export interface EndureDrapedRoute {
  readonly id: string;
  readonly points: readonly EndureDrapedRoutePoint[];
  readonly widthMeters?: number;
  readonly color?: readonly [number, number, number, number];
  readonly altitudeOffsetMeters?: number;
  readonly activeProgress?: number;
  readonly pulseSpeed?: number;
  readonly glowIntensity?: number;
  readonly opacity?: number;
}

export type EndureOverlayVolumeKind =
  | 'wildfireHotspot'
  | 'firePerimeter'
  | 'aqiColumn'
  | 'smokePlume'
  | 'cylinder'
  | 'polygon';

export interface EndureOverlayVolume {
  readonly id: string;
  readonly kind?: EndureOverlayVolumeKind;
  readonly lng?: number;
  readonly lat?: number;
  readonly ring?: readonly (readonly [number, number])[];
  readonly radiusMeters?: number;
  readonly baseAltitudeMeters?: number;
  readonly heightMeters: number;
  readonly color: readonly [number, number, number, number];
  readonly segments?: number;
}

export type EndurePickResult =
  | {
      readonly kind: 'prop';
      readonly batchKey: string;
      readonly assetId: string;
      readonly instanceId?: string | number;
      readonly instanceIndex: number;
      readonly lng: number;
      readonly lat: number;
      readonly elevation: number;
      readonly distanceMeters: number;
    }
  | {
      readonly kind: 'building';
      readonly tileKey: string;
      readonly seed: number;
      readonly osmId?: number;
      readonly name?: string;
      readonly buildingKind?: string;
      readonly modelId?: string;
      readonly landmarkSlug?: string;
      readonly lng: number;
      readonly lat: number;
      readonly elevation: number;
      readonly distanceMeters: number;
    }
  | {
      readonly kind: 'water';
      readonly tileKey: string;
      readonly bodyType?: string;
      readonly lng: number;
      readonly lat: number;
      readonly elevation: number;
      readonly distanceMeters: number;
    }
  | {
      readonly kind: 'sceneModel';
      readonly modelId: number;
      readonly lng: number;
      readonly lat: number;
      readonly elevation: number;
      readonly distanceMeters: number;
    }
  | {
      readonly kind: 'ground';
      readonly lng: number;
      readonly lat: number;
      readonly elevation: number;
      readonly distanceMeters: number;
    };

export interface EndureRasterOverlayConfig {
  readonly id: string;
  readonly urlTemplate: string;
  readonly minZoom?: number;
  readonly maxZoom?: number;
  readonly opacity?: number;
  readonly fadeStartZoom?: number;
  readonly fadeEndZoom?: number;
  readonly visible?: boolean;
  readonly headers?: Readonly<Record<string, string>>;
}

export interface EndureMvtRouteOverlayConfig {
  readonly id: string;
  readonly urlTemplate: string;
  readonly sourceLayer?: string;
  readonly minZoom?: number;
  readonly maxZoom?: number;
  readonly visible?: boolean;
  readonly filterActivityTypes?: readonly string[];
  readonly selectedRouteIds?: readonly string[];
  readonly headers?: Readonly<Record<string, string>>;
}

export interface EndureMvtRouteHit {
  readonly id: string;
  readonly activityType: string;
  readonly username: string;
  readonly displayName: string;
  readonly distanceM: number;
  readonly createdAt: string;
}

export interface EndureUserLocation {
  readonly lng: number;
  readonly lat: number;
  readonly accuracyM?: number;
  readonly headingDeg?: number | null;
  readonly visible: boolean;
}

export interface EndureClusterInputPoint<TId extends number | string = number> {
  readonly id: TId;
  readonly lng: number;
  readonly lat: number;
}

export interface EndureClusterItem<TId extends number | string = number> {
  readonly id: number | TId;
  readonly lng: number;
  readonly lat: number;
  readonly count: number;
  readonly isCluster: boolean;
  readonly expansionZoom: number;
  readonly firstMemberId: TId;
}
