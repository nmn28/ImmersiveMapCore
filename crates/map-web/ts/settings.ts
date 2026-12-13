// Copyright (c) 2025-2026 Endure / ImmersiveMapCore.
// SPDX-License-Identifier: MIT

import type { EndureStylePreset, GroundReliefEncoding, Vector3 } from './types.js';
import { parsePresetSentinel } from './wasmBridge.js';

export interface ImmersiveMapTerrainSource {
  readonly tileURLTemplate: string;
  readonly encoding: GroundReliefEncoding;
  readonly credit: string | null;
}

export const ImmersiveMapTerrainSource: Readonly<{
  make(options: ImmersiveMapTerrainSource): ImmersiveMapTerrainSource;
  readonly mapterhorn: ImmersiveMapTerrainSource;
}> = Object.freeze({
  make(options: ImmersiveMapTerrainSource): ImmersiveMapTerrainSource {
    return Object.freeze({
      tileURLTemplate: options.tileURLTemplate,
      encoding: options.encoding,
      credit: options.credit,
    });
  },
  mapterhorn: Object.freeze({
    tileURLTemplate: 'https://tiles.mapterhorn.com/{z}/{x}/{y}.webp',
    encoding: 'terrarium' as const,
    credit: '© Mapterhorn',
  }),
});

export interface GroundReliefSettingsData {
  readonly isEnabled: boolean;
  readonly source: ImmersiveMapTerrainSource;
  readonly exaggeration: number;
  readonly appearZoom: number;
  readonly collapseZoom: number;
  readonly displacementMaximumZoom: number;
}

export interface ImmersiveMapSettingsData {
  readonly styleBytes: Uint8Array;
  readonly stylePreset: EndureStylePreset | null;
  readonly tiles: {
    readonly network: {
      readonly tileURLTemplate: string;
      readonly tileURLMaximumZoom: number;
      readonly tileArchiveURL: string | null;
      readonly headers?: Readonly<Record<string, string>>;
    };
    readonly groundRelief: GroundReliefSettingsData;
  };
  readonly modelArchive: {
    readonly archiveURL: string | null;
    readonly headers?: Readonly<Record<string, string>>;
  };
  readonly landmarkArchive: {
    readonly archiveURL: string | null;
    readonly headers?: Readonly<Record<string, string>>;
  };
  readonly presentation: {
    readonly isGlobeEnabled: boolean;
    readonly airHandoverStart: number;
    readonly airHandoverEnd: number;
  };
  readonly labels: {
    readonly isEnabled: boolean;
    readonly isPrepared: boolean;
    readonly language: string | null;
  };
  readonly scene: {
    readonly extrusion: {
      readonly buildingsMinimumZoom: number;
      readonly riseSeconds: number;
    };
    readonly shadows: {
      readonly isEnabled: boolean;
      readonly strength: number;
    };
    readonly light: {
      readonly direction: Vector3;
    };
    readonly fog: {
      readonly isEnabled: boolean;
      readonly skyColor?: Vector3;
      readonly horizonColor?: Vector3;
    };
    readonly groundFog: {
      readonly isEnabled: boolean;
      readonly color?: Vector3;
    };
    readonly trees: {
      readonly isEnabled: boolean;
    };
    readonly starfield: {
      readonly brightnessMin: number;
      readonly brightnessMax: number;
    };
    readonly transparentSpace: boolean;
  };
  readonly camera: {
    readonly minimumZoom: number;
    readonly maximumZoom: number;
    readonly minimumPitch: number;
    readonly maximumPitch: number;
    readonly doubleTapZoomEnabled: boolean;
  };
}

export type ImmersiveMapSettingsSource = ImmersiveMapSettings | Uint8Array | ArrayBuffer;

function toUint8Array(bytes: Uint8Array | ArrayBuffer): Uint8Array {
  return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
}

function defaultSettingsData(styleBytes: Uint8Array): ImmersiveMapSettingsData {
  const preset = parsePresetSentinel(styleBytes);
  return {
    styleBytes,
    stylePreset: preset,
    tiles: {
      network: {
        tileURLTemplate: '',
        tileURLMaximumZoom: 15,
        tileArchiveURL: null,
      },
      groundRelief: {
        isEnabled: false,
        source: ImmersiveMapTerrainSource.mapterhorn,
        exaggeration: 1,
        appearZoom: 10,
        collapseZoom: Number.POSITIVE_INFINITY,
        displacementMaximumZoom: 12,
      },
    },
    modelArchive: {
      archiveURL: null,
    },
    landmarkArchive: {
      archiveURL: null,
    },
    presentation: {
      isGlobeEnabled: true,
      airHandoverStart: 0.2,
      airHandoverEnd: 0.8,
    },
    labels: {
      isEnabled: true,
      isPrepared: true,
      language: null,
    },
    scene: {
      extrusion: {
        buildingsMinimumZoom: 14,
        riseSeconds: 0.35,
      },
      shadows: {
        isEnabled: true,
        strength: 0.36,
      },
      light: {
        direction: [0.45, -0.45, 0.77],
      },
      fog: {
        isEnabled: true,
      },
      groundFog: {
        isEnabled: true,
      },
      trees: {
        isEnabled: true,
      },
      starfield: {
        brightnessMin: 0.2,
        brightnessMax: 1.0,
      },
      transparentSpace: false,
    },
    camera: {
      minimumZoom: 0,
      maximumZoom: 22,
      minimumPitch: 0,
      maximumPitch: 1.48,
      doubleTapZoomEnabled: true,
    },
  };
}

/**
 * Immutable fluent map configuration builder matching `@artembobkin/immersive-map`'s
 * `ImmersiveMapSettings` API.
 */
export class ImmersiveMapSettings {
  readonly data: ImmersiveMapSettingsData;

  constructor(data: ImmersiveMapSettingsData) {
    this.data = data;
  }

  get tiles(): ImmersiveMapSettingsData['tiles'] {
    return this.data.tiles;
  }

  get presentation(): ImmersiveMapSettingsData['presentation'] {
    return this.data.presentation;
  }

  get scene(): ImmersiveMapSettingsData['scene'] {
    return this.data.scene;
  }

  get camera(): ImmersiveMapSettingsData['camera'] {
    return this.data.camera;
  }

  static of(source: ImmersiveMapSettingsSource): ImmersiveMapSettings {
    if (source instanceof ImmersiveMapSettings) return source;
    return ImmersiveMapSettings.fromStyleFile(source);
  }

  static from(data: ImmersiveMapSettingsData | ImmersiveMapSettings): ImmersiveMapSettings {
    return data instanceof ImmersiveMapSettings ? data : new ImmersiveMapSettings(data);
  }

  static fromStyleFile(bytes: Uint8Array | ArrayBuffer): ImmersiveMapSettings {
    return new ImmersiveMapSettings(defaultSettingsData(toUint8Array(bytes)));
  }

  toData(): ImmersiveMapSettingsData {
    return this.data;
  }

  toJSON(): ImmersiveMapSettingsData {
    return this.data;
  }

  tileURLTemplate(
    template: string,
    maximumZoom: number,
    headers?: Readonly<Record<string, string>>,
  ): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      tiles: {
        ...this.data.tiles,
        network: {
          ...this.data.tiles.network,
          tileURLTemplate: template,
          tileURLMaximumZoom: maximumZoom,
          tileArchiveURL: null,
          headers,
        },
      },
    });
  }

  tileArchive(
    archiveURL: string,
    headers?: Readonly<Record<string, string>>,
  ): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      tiles: {
        ...this.data.tiles,
        network: {
          ...this.data.tiles.network,
          tileArchiveURL: archiveURL,
          headers,
        },
      },
    });
  }

  modelArchive(
    archiveURL: string | null,
    headers?: Readonly<Record<string, string>>,
  ): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      modelArchive: {
        archiveURL,
        headers,
      },
    });
  }

  landmarkArchive(
    archiveURL: string | null,
    headers?: Readonly<Record<string, string>>,
  ): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      landmarkArchive: {
        archiveURL,
        headers,
      },
    });
  }

  terrain(source: ImmersiveMapTerrainSource): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      tiles: {
        ...this.data.tiles,
        groundRelief: {
          ...this.data.tiles.groundRelief,
          source,
        },
      },
    });
  }

  groundRelief(options: {
    readonly isEnabled?: boolean;
    readonly exaggeration?: number;
    readonly appearZoom?: number;
    readonly collapseZoom?: number;
    readonly displacementMaximumZoom?: number;
    readonly [key: string]: unknown;
  }): ImmersiveMapSettings {
    const gr = this.data.tiles.groundRelief;
    return new ImmersiveMapSettings({
      ...this.data,
      tiles: {
        ...this.data.tiles,
        groundRelief: {
          ...gr,
          isEnabled: options.isEnabled ?? gr.isEnabled,
          exaggeration: options.exaggeration ?? gr.exaggeration,
          appearZoom: options.appearZoom ?? gr.appearZoom,
          collapseZoom: options.collapseZoom ?? gr.collapseZoom,
          displacementMaximumZoom: options.displacementMaximumZoom ?? gr.displacementMaximumZoom,
        },
      },
    });
  }

  globe(options: {
    readonly isEnabled?: boolean;
    readonly airHandoverStart?: number;
    readonly airHandoverEnd?: number;
  }): ImmersiveMapSettings {
    const p = this.data.presentation;
    return new ImmersiveMapSettings({
      ...this.data,
      presentation: {
        isGlobeEnabled: options.isEnabled ?? p.isGlobeEnabled,
        airHandoverStart: options.airHandoverStart ?? p.airHandoverStart,
        airHandoverEnd: options.airHandoverEnd ?? p.airHandoverEnd,
      },
    });
  }

  labels(options: {
    readonly isEnabled?: boolean;
    readonly isPrepared?: boolean;
  }): ImmersiveMapSettings {
    const l = this.data.labels;
    return new ImmersiveMapSettings({
      ...this.data,
      labels: {
        ...l,
        isEnabled: options.isEnabled ?? l.isEnabled,
        isPrepared: options.isPrepared ?? l.isPrepared,
      },
    });
  }

  labelSettings(options: {
    readonly isEnabled?: boolean;
    readonly language?: string | { readonly code: string } | null;
  }): ImmersiveMapSettings {
    const l = this.data.labels;
    const lang =
      options.language === undefined
        ? l.language
        : typeof options.language === 'string' || options.language === null
          ? options.language
          : options.language.code;
    return new ImmersiveMapSettings({
      ...this.data,
      labels: {
        ...l,
        isEnabled: options.isEnabled ?? l.isEnabled,
        language: lang,
      },
    });
  }

  buildingExtrusion(options: {
    readonly buildingsMinimumZoom?: number;
    readonly riseSeconds?: number;
  }): ImmersiveMapSettings {
    const ex = this.data.scene.extrusion;
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        extrusion: {
          buildingsMinimumZoom: options.buildingsMinimumZoom ?? ex.buildingsMinimumZoom,
          riseSeconds: options.riseSeconds ?? ex.riseSeconds,
        },
      },
    });
  }

  shadows(options: {
    readonly isEnabled?: boolean;
    readonly strength?: number | Record<number, number>;
    readonly [key: string]: unknown;
  }): ImmersiveMapSettings {
    const sh = this.data.scene.shadows;
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        shadows: {
          isEnabled: options.isEnabled ?? sh.isEnabled,
          strength: typeof options.strength === 'number' ? options.strength : sh.strength,
        },
      },
    });
  }

  shadowSettings(options: { readonly isEnabled?: boolean; readonly strength?: number }): ImmersiveMapSettings {
    return this.shadows(options);
  }

  trees(options: { readonly isEnabled?: boolean; readonly [key: string]: unknown }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        trees: {
          isEnabled: options.isEnabled ?? this.data.scene.trees.isEnabled,
        },
      },
    });
  }

  sceneLight(options: { readonly direction: Vector3 }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        light: { direction: options.direction },
      },
    });
  }

  fog(options: { readonly isEnabled: boolean }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        fog: { ...this.data.scene.fog, isEnabled: options.isEnabled },
      },
    });
  }

  fogSettings(options: {
    readonly isEnabled?: boolean;
    readonly skyColor?: Vector3;
    readonly horizonColor?: Vector3;
  }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        fog: {
          isEnabled: options.isEnabled ?? this.data.scene.fog.isEnabled,
          skyColor: options.skyColor ?? this.data.scene.fog.skyColor,
          horizonColor: options.horizonColor ?? this.data.scene.fog.horizonColor,
        },
      },
    });
  }

  groundFog(options: {
    readonly isEnabled?: boolean;
    readonly color?: Vector3;
    readonly [key: string]: unknown;
  }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        groundFog: {
          isEnabled: options.isEnabled ?? true,
          color: options.color ?? this.data.scene.groundFog.color,
        },
      },
    });
  }

  sceneSettings(options: Partial<ImmersiveMapSettingsData['scene']>): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: {
        ...this.data.scene,
        ...options,
      },
    });
  }

  transparentSpace(isTransparent: boolean): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      scene: { ...this.data.scene, transparentSpace: isTransparent },
    });
  }

  zoomRange(options: { readonly minimum?: number; readonly maximum?: number }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      camera: {
        ...this.data.camera,
        minimumZoom: options.minimum ?? this.data.camera.minimumZoom,
        maximumZoom: options.maximum ?? this.data.camera.maximumZoom,
      },
    });
  }

  pitchRange(options: { readonly minimum?: number; readonly maximum?: number }): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      camera: {
        ...this.data.camera,
        minimumPitch: options.minimum ?? this.data.camera.minimumPitch,
        maximumPitch: options.maximum ?? this.data.camera.maximumPitch,
      },
    });
  }

  doubleTapZoom(isEnabled: boolean): ImmersiveMapSettings {
    return new ImmersiveMapSettings({
      ...this.data,
      camera: {
        ...this.data.camera,
        doubleTapZoomEnabled: isEnabled,
      },
    });
  }
}
