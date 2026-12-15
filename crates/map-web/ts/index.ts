// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

export {
  IDLE_AMBIENT_FPS,
  IDLE_AMBIENT_INTERVAL_MS,
  IDLE_PAUSE_AFTER_MS,
  ImmersiveMap,
  WebRenderDemandPolicy,
  parseBackendParam,
} from './immersiveMap.js';
export type {
  ImmersiveMapBackend,
  ImmersiveMapOptions,
  RenderDemandInputs,
  RenderScheduleDecision,
} from './immersiveMap.js';

export { ImmersiveMapSettings, ImmersiveMapTerrainSource } from './settings.js';
export type {
  GroundReliefSettingsData,
  ImmersiveMapSettingsData,
  ImmersiveMapSettingsSource,
} from './settings.js';

export {
  CameraFlightOptions,
  ImmersiveMapCameraAngleLimits,
  ImmersiveMapCameraBearingLimits,
  ImmersiveMapCameraController,
  ImmersiveMapCameraJumpOptions,
  ImmersiveMapCameraPosition,
  ImmersiveMapCameraSnapshot,
  cameraPositionFromOption,
  computeFitBoundsCameraPosition,
  normalizedBearing,
  viewFromCameraPosition,
} from './camera.js';
export type {
  CameraCompletion,
  CameraFlightAltitudeStyle,
  CameraFlightRouteStyle,
  CameraProjectionHost,
  ImmersiveMapCameraOption,
} from './camera.js';

export {
  ImmersiveMapEndureController,
  ImmersiveMapLayer,
  ImmersiveMapLayersController,
  ImmersiveMapPin,
  ImmersiveMapPinsController,
  ImmersiveMapPointStyle,
  ImmersiveMapPolygonStyle,
  ImmersiveMapPolylineStyle,
  ImmersiveMapSceneModel,
  ImmersiveMapSceneModelSource,
  ImmersiveMapSceneModelsController,
  PinImageSource,
  pinCountBadge,
} from './controllers.js';

export {
  ArchiveDirectoryCache,
  TileWorkerPool,
  defaultWorkerPoolSize,
} from './worker/pool.js';
export type {
  TerrainJobResult,
  TileJobResult,
  TileWorkerPoolOptions,
} from './worker/pool.js';
export type {
  ExternalTerrainJob,
  ExternalTileJob,
  FromWorker,
  TerrainWorkerOutcome,
  TileCoord,
  TileWorkerOutcome,
  ToWorker,
} from './worker/protocol.js';

export {
  clusterPoints,
  clusterPointsFlat,
  computeRasterZoomOpacity,
  endureStyleBytes,
  ensureWasmLoaded,
  getLoadedWasm,
  getWasmLoadTimings,
  parseImmKitV2Directory,
  parseImmKitV2Header,
  preloadMapWasm,
  resolveWasmUrl,
  routeActivityColor,
} from './wasmBridge.js';
export type {
  WasmLoadTimings,
  WasmMapEngine,
  WasmMapWebModule,
  WasmRenderStats,
} from './wasmBridge.js';

export {
  ENDURE_CLUSTER_OUTPUT_STRIDE,
  ENDURE_DEFAULT_CLUSTER_MAX_ZOOM,
  ENDURE_DEFAULT_CLUSTER_RADIUS_PX,
  ENDURE_DEFAULT_CULL_DISTANCE_METERS,
  ENDURE_ENVIRONMENT_UNIFORM_BYTES,
  ENDURE_MAX_MVT_LRU_TILES,
  ENDURE_MAX_RASTER_LRU_TILES,
  geoCoordinate,
  groundReliefEncodings,
} from './types.js';

export type {
  CameraBoundsInput,
  CameraFitBoundsOptions,
  CameraFitBoundsPadding,
  ClosedRange,
  EndureAvatarCutout,
  EndureBuildingPickSpan,
  EndureClusterInputPoint,
  EndureClusterItem,
  EndureDrapedRoute,
  EndureDrapedRoutePoint,
  EndureEnvironmentConfig,
  EndureGpuStats,
  EndureGroundContactReport,
  EndureGroundContactSample,
  EndureGroundWaterTileInput,
  EndureInstanceCategory,
  EndureInstanceInput,
  EndureInstancedAssetMesh,
  EndureKitModuleMeshInput,
  EndureKitTileInstancesInput,
  EndureKitTileRange,
  EndureLightningBolt,
  EndureMvtRouteHit,
  EndureMvtRouteOverlayConfig,
  EndureOverlayVolume,
  EndureOverlayVolumeKind,
  EndurePickResult,
  EndureProceduralBuildingTileInput,
  EndureRasterOverlayConfig,
  EndureStylePreset,
  EndureTextureSource,
  EndureUserLocation,
  EndureWeatherConfig,
  EndureWeatherSpecies,
  FrameEvent,
  GeoCoordinate,
  GroundReliefEncoding,
  ImmKitV2DirEntry,
  ImmKitV2Directory,
  ImmKitV2Header,
  ImmersiveMapGeoJSONSource,
  ImmersiveMapLayerOptions,
  ImmersiveMapLayerTapEvent,
  ImmersiveMapLongPressEvent,
  ImmersiveMapPinOptions,
  ImmersiveMapPinTapEvent,
  ImmersiveMapPoint,
  ImmersiveMapPointStyleOptions,
  ImmersiveMapPolygon,
  ImmersiveMapPolygonStyleOptions,
  ImmersiveMapPolyline,
  ImmersiveMapPolylineStyleOptions,
  ImmersiveMapSceneModelOptions,
  ImmersiveMapSceneModelTapEvent,
  ImmersiveMapScreenPoint,
  ImmersiveMapShapesSource,
  MapView,
  PinClusterPolicy,
  PinCountBadge,
  PinImage,
  RenderDemandTier,
  Rgba,
  SceneModelAssetFormat,
  SceneModelOrientation,
  SceneModelPose,
  Vec2,
  Vector3,
} from './types.js';
