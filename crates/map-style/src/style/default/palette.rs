// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Every colour the built-in style draws in, its fills, lines and
//! buildings, its labels and its route signs
//! (the Swift `ProtomapsBasemapColor`): one place of the palette each,
//! worked out from the theme on the CPU when the palette is read, never by
//! the rules. A colour the rules used to derive from the theme (a tunnel's
//! tone, a casing, the vegetation's blend toward the shared green of the
//! coarse tiles, the softened borders) is a place of its own here, so the rules name a place and the frame reads the colour.
//!
//! The places follow `BasemapColor::all`, whatever the theme: a theme
//! recoloured keeps every place, so the prepared tiles keep naming the
//! right colours.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::style::default::{
    BiomeStyles, LabelAppearance, LabelStyles, PoiCategoryColors, ProtomapsBasemapDefaultMapStyle, ProtomapsBasemapTheme,
    RoadClass, RoadLayerStyles,
};
use crate::support::{RgbCurve, RgbaCurve};
use crate::style::{ColorId, Palette, PaletteColor, RouteShieldAppearance, RouteShieldLook, RouteShieldSign};
use crate::{Float3, Float4};

/// A place of the built-in style's palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BasemapColor {
    Land,
    Water,
    /// A culverted waterway: the water at the tunnel opacity.
    WaterTunnel,
    Sand,
    Ice,
    Residential,
    Industrial,
    Wood,
    Grass,
    Farmland,
    Wetland,
    Aeroway,
    /// The faint green of a protected area over the land.
    ProtectedArea,
    /// A paved pedestrian plaza, square, or bridge deck distinct from raw land.
    Pedestrian,
    /// A class of the raster-derived land cover, blended toward the grass
    /// by a step of `VEGETATION_BLEND_AMOUNTS`.
    Vegetation(Vegetation, usize),
    Biome(Biome),
    /// The overview's road network, the main roads (`true`) or the rest.
    OverviewNetwork(bool),
    Boundary(Boundary),
    Building,
    /// A road of the country view, a stroke among the ground's lines, in a
    /// tunnel or not: the class's colour with every stop it has.
    OverviewRoad(RoadClass, bool),
    /// A road on the road path, its tunnel and its casing: the class's
    /// colour with the stops its tiles' zooms reach.
    Road(RoadClass),
    RoadTunnel(RoadClass),
    RoadCasing(RoadClass),
    RoadMarking,
    Rail,
    RailTunnel,
    /// A slot of the theme's labels, its letters or its halo.
    Label(LabelSlot, LabelPart),
    /// A house number's letters (`LabelStyles::address_fill_color`).
    Address,
    /// The plate of a category of POIs and the colour of their names
    /// (`PoiCategoryColors`).
    PoiPlate(PoiPlate),
    /// A colour of a route sign of the theme (`RouteShields`), by the sign's
    /// place: a rule's index, or the rules' count for the fallback. The
    /// signs follow the fixed colours in the palette, four colours a sign
    /// (`SHIELD_PART_COUNT`), so their count is the theme's rules'.
    Shield(usize, ShieldPart),
}

/// A slot of the theme's labels (`LabelStyles`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LabelSlot {
    City,
    Town,
    District,
    Country,
    Region,
    Poi,
    Water,
    Road,
}

impl LabelSlot {
    pub const ALL: [LabelSlot; 8] = [
        LabelSlot::City,
        LabelSlot::Town,
        LabelSlot::District,
        LabelSlot::Country,
        LabelSlot::Region,
        LabelSlot::Poi,
        LabelSlot::Water,
        LabelSlot::Road,
    ];

    /// The slot's appearance in the labels of a theme.
    pub fn appearance(self, labels: &LabelStyles) -> &LabelAppearance {
        match self {
            LabelSlot::City => &labels.city,
            LabelSlot::Town => &labels.town,
            LabelSlot::District => &labels.district,
            LabelSlot::Country => &labels.country,
            LabelSlot::Region => &labels.region,
            LabelSlot::Poi => &labels.poi,
            LabelSlot::Water => &labels.water,
            LabelSlot::Road => &labels.road,
        }
    }
}

/// The letters of a label or its halo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LabelPart {
    Fill,
    Stroke,
}

impl LabelPart {
    pub const ALL: [LabelPart; 2] = [LabelPart::Fill, LabelPart::Stroke];
}

/// A category of POIs (`PoiCategoryColors`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoiPlate {
    Food,
    Coffee,
    Bar,
    Shop,
    Hotel,
    Health,
    Education,
    Culture,
    Leisure,
    Transport,
    Civic,
    Worship,
}

impl PoiPlate {
    pub const ALL: [PoiPlate; 12] = [
        PoiPlate::Food,
        PoiPlate::Coffee,
        PoiPlate::Bar,
        PoiPlate::Shop,
        PoiPlate::Hotel,
        PoiPlate::Health,
        PoiPlate::Education,
        PoiPlate::Culture,
        PoiPlate::Leisure,
        PoiPlate::Transport,
        PoiPlate::Civic,
        PoiPlate::Worship,
    ];

    pub fn color(self, plates: &PoiCategoryColors) -> &RgbCurve {
        match self {
            PoiPlate::Food => &plates.food,
            PoiPlate::Coffee => &plates.coffee,
            PoiPlate::Bar => &plates.bar,
            PoiPlate::Shop => &plates.shop,
            PoiPlate::Hotel => &plates.hotel,
            PoiPlate::Health => &plates.health,
            PoiPlate::Education => &plates.education,
            PoiPlate::Culture => &plates.culture,
            PoiPlate::Leisure => &plates.leisure,
            PoiPlate::Transport => &plates.transport,
            PoiPlate::Civic => &plates.civic,
            PoiPlate::Worship => &plates.worship,
        }
    }
}

/// A colour of a route sign.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShieldPart {
    Fill = 0,
    Text = 1,
    Border = 2,
    /// The band across the top, the plate's fill for a sign with none.
    Header = 3,
}

impl ShieldPart {
    pub const ALL: [ShieldPart; 4] = [ShieldPart::Fill, ShieldPart::Text, ShieldPart::Border, ShieldPart::Header];
}

/// The three classes of the land cover that blend toward the grass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Vegetation {
    Grassland,
    Farmland,
    Forest,
}

impl Vegetation {
    pub const ALL: [Vegetation; 3] = [Vegetation::Grassland, Vegetation::Farmland, Vegetation::Forest];
}

/// The biomes of the overview, and the cover tones over them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Biome {
    TropicalMoistForest,
    TropicalDryForest,
    TropicalConiferForest,
    TemperateBroadleafForest,
    TemperateConiferForest,
    BorealForest,
    TropicalGrassland,
    TemperateGrassland,
    FloodedGrassland,
    MontaneGrassland,
    Tundra,
    MediterraneanScrub,
    Desert,
    Mangrove,
    ForestCover,
    FarmlandCover,
    BarrenCover,
}

impl Biome {
    pub const ALL: [Biome; 17] = [
        Biome::TropicalMoistForest,
        Biome::TropicalDryForest,
        Biome::TropicalConiferForest,
        Biome::TemperateBroadleafForest,
        Biome::TemperateConiferForest,
        Biome::BorealForest,
        Biome::TropicalGrassland,
        Biome::TemperateGrassland,
        Biome::FloodedGrassland,
        Biome::MontaneGrassland,
        Biome::Tundra,
        Biome::MediterraneanScrub,
        Biome::Desert,
        Biome::Mangrove,
        Biome::ForestCover,
        Biome::FarmlandCover,
        Biome::BarrenCover,
    ];

    /// The biome's tone in a theme's biomes.
    pub fn color(self, biomes: &BiomeStyles) -> &RgbaCurve {
        match self {
            Biome::TropicalMoistForest => &biomes.tropical_moist_forest,
            Biome::TropicalDryForest => &biomes.tropical_dry_forest,
            Biome::TropicalConiferForest => &biomes.tropical_conifer_forest,
            Biome::TemperateBroadleafForest => &biomes.temperate_broadleaf_forest,
            Biome::TemperateConiferForest => &biomes.temperate_conifer_forest,
            Biome::BorealForest => &biomes.boreal_forest,
            Biome::TropicalGrassland => &biomes.tropical_grassland,
            Biome::TemperateGrassland => &biomes.temperate_grassland,
            Biome::FloodedGrassland => &biomes.flooded_grassland,
            Biome::MontaneGrassland => &biomes.montane_grassland,
            Biome::Tundra => &biomes.tundra,
            Biome::MediterraneanScrub => &biomes.mediterranean_scrub,
            Biome::Desert => &biomes.desert,
            Biome::Mangrove => &biomes.mangrove,
            Biome::ForestCover => &biomes.forest_cover,
            Biome::FarmlandCover => &biomes.farmland_cover,
            Biome::BarrenCover => &biomes.barren_cover,
        }
    }
}

/// The borders by level, each softened toward white and made translucent
/// by its own amounts, the country and the region apart over the globe and
/// a country (tile zoom 6 and under). A national border is a reference
/// line, not the subject of the map: it draws through the fills, half
/// transparent, and over a country or the globe it lightens a little. Still
/// the strongest line of the family at every zoom, so it stands apart from
/// the regional borders by colour as well as by being the one solid line
/// among them. Regional borders are a step lighter and more transparent
/// than the national ones at every zoom, and over a country or the globe,
/// where the lines are the one cold hue in the frame and a full purple
/// reads as scribble, they lighten further.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Boundary {
    CountryOverview,
    Country,
    RegionOverview,
    Region,
    Local,
}

impl Boundary {
    pub const ALL: [Boundary; 5] =
        [Boundary::CountryOverview, Boundary::Country, Boundary::RegionOverview, Boundary::Region, Boundary::Local];

    /// How far toward white and how opaque the border's tone is.
    pub fn softening(self) -> (f32, f32) {
        match self {
            Boundary::CountryOverview => (0.15, 0.55),
            Boundary::Country => (0.0, 0.65),
            Boundary::RegionOverview => (0.45, 0.45),
            Boundary::Region => (0.2, 0.6),
            Boundary::Local => (0.45, 0.55),
        }
    }
}

impl BasemapColor {
    /// How far the vegetation classes blend toward the grass, by step: the
    /// full merge of the globe's tiles (zoom 2 and under) first, the
    /// unmixed palette (zoom 8 and over) last.
    /// The colours of one route sign in the palette (`ShieldPart`).
    pub const SHIELD_PART_COUNT: usize = ShieldPart::ALL.len();

    pub const VEGETATION_BLEND_AMOUNTS: [f32; 7] = [1.0, 0.5, 0.3, 0.15, 0.08, 0.04, 0.0];

    /// The road classes with a tone of their own on the street map: the
    /// `Other` class wears the minor road's.
    pub const ROAD_CLASSES: [RoadClass; 8] = [
        RoadClass::Motorway,
        RoadClass::Trunk,
        RoadClass::Primary,
        RoadClass::Secondary,
        RoadClass::Tertiary,
        RoadClass::Minor,
        RoadClass::Service,
        RoadClass::Path,
    ];

    /// The road classes of the overview era
    /// (`ProtomapsBasemapDefaultMapStyle::overview_road_stroke`).
    pub const OVERVIEW_ROAD_CLASSES: [RoadClass; 5] =
        [RoadClass::Motorway, RoadClass::Trunk, RoadClass::Primary, RoadClass::Secondary, RoadClass::Tertiary];

    /// The blend step of a tile zoom: the full merge exists for the globe
    /// (z0-2), where raster blobs must disappear into one green mass. It
    /// releases fast below that: a half blend held into the country zooms
    /// kept every class the same green family while leaving the blob edges
    /// visible, which read as camouflage blotches over a plain that is
    /// two-thirds cropland. By z5 the ground and the fields are back to
    /// their own near-cream tones and forests are the one green left on
    /// them.
    pub fn vegetation_step(tile_zoom: i32) -> usize {
        (tile_zoom - 2).clamp(0, Self::VEGETATION_BLEND_AMOUNTS.len() as i32 - 1) as usize
    }

    /// Every place of the palette, in the order they are laid in it.
    pub fn all() -> &'static [BasemapColor] {
        static ALL: OnceLock<Vec<BasemapColor>> = OnceLock::new();
        ALL.get_or_init(|| {
            use BasemapColor::*;
            let mut colors = vec![
                Land,
                Water,
                WaterTunnel,
                Sand,
                Ice,
                Residential,
                Industrial,
                Wood,
                Grass,
                Farmland,
                Wetland,
                Aeroway,
                ProtectedArea,
                Pedestrian,
            ];
            for vegetation in self::Vegetation::ALL {
                for step in 0..Self::VEGETATION_BLEND_AMOUNTS.len() {
                    colors.push(Vegetation(vegetation, step));
                }
            }
            colors.extend(self::Biome::ALL.map(Biome));
            colors.extend([OverviewNetwork(true), OverviewNetwork(false)]);
            colors.extend(self::Boundary::ALL.map(Boundary));
            colors.push(Building);
            for road_class in Self::OVERVIEW_ROAD_CLASSES {
                colors.push(OverviewRoad(road_class, false));
                colors.push(OverviewRoad(road_class, true));
            }
            for road_class in Self::ROAD_CLASSES {
                colors.extend([Road(road_class), RoadTunnel(road_class), RoadCasing(road_class)]);
            }
            colors.extend([RoadMarking, Rail, RailTunnel]);
            for slot in self::LabelSlot::ALL {
                colors.extend(self::LabelPart::ALL.map(|part| Label(slot, part)));
            }
            colors.push(Address);
            colors.extend(self::PoiPlate::ALL.map(PoiPlate));
            colors
        })
    }

    /// The place of the colour in the style's palette, transparent for a
    /// colour the palette has no place for.
    pub fn id(self) -> ColorId {
        if let BasemapColor::Shield(slot, part) = self {
            return Palette::id_of_style_color_at(Self::all().len() + slot * Self::SHIELD_PART_COUNT + part as usize);
        }
        static IDS: OnceLock<HashMap<BasemapColor, ColorId>> = OnceLock::new();
        let ids = IDS.get_or_init(|| {
            Self::all().iter().enumerate().map(|(index, color)| (*color, Palette::id_of_style_color_at(index))).collect()
        });
        ids.get(&self.normalized()).copied().unwrap_or(ColorId::TRANSPARENT)
    }

    /// The place a colour shares with another: the `Other` road class wears
    /// the minor road's tones.
    fn normalized(self) -> BasemapColor {
        match self {
            BasemapColor::Road(RoadClass::Other) => BasemapColor::Road(RoadClass::Minor),
            BasemapColor::RoadTunnel(RoadClass::Other) => BasemapColor::RoadTunnel(RoadClass::Minor),
            BasemapColor::RoadCasing(RoadClass::Other) => BasemapColor::RoadCasing(RoadClass::Minor),
            other => other,
        }
    }

    /// The palette of a theme, every place of `all` in its colour.
    pub fn palette(theme: &ProtomapsBasemapTheme) -> Palette {
        let mut colors: Vec<PaletteColor> = Self::all().iter().map(|color| color.palette_color(theme)).collect();
        // The signs of the rules, then the fallback's, in the order `id`
        // counts them.
        for slot in 0..=theme.route_shields.rules.len() {
            colors.extend(ShieldPart::ALL.map(|part| BasemapColor::Shield(slot, part).palette_color(theme)));
        }
        Palette::new(colors)
    }

    /// The colour of the place in a theme, with the stops the theme gives
    /// it.
    pub fn palette_color(self, theme: &ProtomapsBasemapTheme) -> PaletteColor {
        let layers = &theme.layers;
        let plain = |color: &RgbaCurve| PaletteColor::new(color.clone());
        match self {
            BasemapColor::Land => plain(&layers.land),
            BasemapColor::Water => plain(&layers.water),
            BasemapColor::WaterTunnel => PaletteColor::new(layers.water.map(tunnel_tone)),
            BasemapColor::Sand => plain(&layers.sand),
            BasemapColor::Ice => plain(&layers.ice),
            BasemapColor::Residential => plain(&layers.residential),
            BasemapColor::Industrial => plain(&layers.industrial),
            BasemapColor::Wood => plain(&layers.wood),
            BasemapColor::Grass => plain(&layers.grass),
            BasemapColor::Farmland => plain(&layers.farmland),
            BasemapColor::Wetland => plain(&layers.wetland),
            BasemapColor::Aeroway => plain(&layers.aeroway),
            BasemapColor::ProtectedArea => PaletteColor::blended(layers.land.clone(), layers.grass.clone(), 0.25),
            BasemapColor::Pedestrian => PaletteColor::new(layers.land.map(plaza_tone)),
            BasemapColor::Vegetation(vegetation, step) => {
                let amount = Self::VEGETATION_BLEND_AMOUNTS[step.min(Self::VEGETATION_BLEND_AMOUNTS.len() - 1)];
                let (own, amount) = match vegetation {
                    Vegetation::Grassland => (&layers.land, amount),
                    Vegetation::Farmland => (&layers.farmland, amount),
                    Vegetation::Forest => (&layers.wood, amount * 0.75),
                };
                PaletteColor::blended(own.clone(), layers.grass.clone(), amount)
            }
            BasemapColor::Biome(biome) => plain(biome.color(&layers.biomes)),
            BasemapColor::OverviewNetwork(major) => {
                plain(if major { &layers.overview_roads.major } else { &layers.overview_roads.minor })
            }
            BasemapColor::Boundary(boundary) => {
                let (toward_white, alpha) = boundary.softening();
                PaletteColor::new(layers.boundary.map(|color| softened_boundary_color(color, toward_white, alpha)))
            }
            BasemapColor::Building => plain(&theme.features.building_fill_color),
            BasemapColor::OverviewRoad(road_class, tunnel) => {
                let color = road_color(road_class, &layers.roads);
                if tunnel { PaletteColor::new(color.map(tunnel_tone)) } else { plain(color) }
            }
            BasemapColor::Road(road_class) => PaletteColor::new(Self::path_road_color(road_class, theme)),
            BasemapColor::RoadTunnel(road_class) => {
                PaletteColor::new(Self::path_road_color(road_class, theme).map(tunnel_tone))
            }
            BasemapColor::RoadCasing(road_class) => {
                PaletteColor::new(Self::path_road_color(road_class, theme).map(road_casing_color))
            }
            BasemapColor::RoadMarking => plain(&layers.roads.marking),
            BasemapColor::Rail => plain(&layers.roads.rail),
            BasemapColor::RailTunnel => PaletteColor::new(layers.roads.rail.map(tunnel_tone)),
            BasemapColor::Label(slot, part) => {
                let appearance = slot.appearance(&theme.labels);
                let tone = if part == LabelPart::Fill { &appearance.fill_color } else { &appearance.stroke_color };
                PaletteColor::new(tone.map(opaque))
            }
            BasemapColor::Address => PaletteColor::new(theme.labels.address_fill_color.map(opaque)),
            BasemapColor::PoiPlate(plate) => PaletteColor::new(plate.color(&theme.labels.poi_categories).map(opaque)),
            BasemapColor::Shield(slot, part) => {
                let shields = &theme.route_shields;
                let look = if slot < shields.rules.len() { &shields.rules[slot].appearance } else { &shields.fallback };
                // A rule that signs nothing keeps its four places, in white.
                let Some(look) = look else { return PaletteColor::new([1.0; 4]) };
                let tone = match part {
                    ShieldPart::Fill => &look.fill_color,
                    ShieldPart::Text => &look.text_color,
                    ShieldPart::Border => &look.border_color,
                    ShieldPart::Header => look.header_color.as_ref().unwrap_or(&look.fill_color),
                };
                PaletteColor::new(tone.map(opaque))
            }
        }
    }

    /// A road's colour as the road path reads it, from the first zoom its
    /// tiles draw at. The stops below it are the country view's
    /// (`OverviewRoad`): a veil there does not make the streets translucent,
    /// which would cost them the pass that shades a pixel once.
    fn path_road_color(road_class: RoadClass, theme: &ProtomapsBasemapTheme) -> RgbaCurve {
        let zoom = f64::from(ProtomapsBasemapDefaultMapStyle::ROAD_PATH_MINIMUM_TILE_ZOOM);
        road_color(road_class, &theme.layers.roads).from_zoom(zoom)
    }
}

// The tones the palette derives.

/// An RGB as a colour of the palette: opaque.
fn opaque(color: Float3) -> Float4 {
    [color[0], color[1], color[2], 1.0]
}

/// The sign of a theme as a road carries it, naming the palette's colours
/// of the sign's slot (`BasemapColor::Shield`): a rule's index, or the
/// rules' count for the fallback.
pub fn shield_appearance(look: &RouteShieldLook, slot: usize) -> RouteShieldAppearance {
    RouteShieldSign {
        shape: look.shape,
        fill_color: BasemapColor::Shield(slot, ShieldPart::Fill).id(),
        text_color: BasemapColor::Shield(slot, ShieldPart::Text).id(),
        border_color: BasemapColor::Shield(slot, ShieldPart::Border).id(),
        border_em: look.border_em,
        corner_radius_em: look.corner_radius_em,
        padding_em: look.padding_em,
        header_color: look.header_color.as_ref().map(|_| BasemapColor::Shield(slot, ShieldPart::Header).id()),
        header_fraction: look.header_fraction,
    }
}

/// `color` at the tunnel opacity, under its own alpha.
pub fn tunnel_tone(color: Float4) -> Float4 {
    [color[0], color[1], color[2], color[3] * ProtomapsBasemapDefaultMapStyle::TUNNEL_FILL_OPACITY]
}

/// Subtle paved plaza tone derived from `land` so pedestrian squares read distinctly
/// from bare land in both light and dark themes.
pub fn plaza_tone(land: Float4) -> Float4 {
    let luma = 0.2126 * land[0] + 0.7152 * land[1] + 0.0722 * land[2];
    if luma < 0.35 {
        [(land[0] + 0.058).min(1.0), (land[1] + 0.058).min(1.0), (land[2] + 0.066).min(1.0), land[3]]
    } else {
        [(land[0] - 0.045).max(0.0), (land[1] - 0.048).max(0.0), (land[2] - 0.055).max(0.0), land[3]]
    }
}

/// The boundary tone moved toward white by `amount`, its alpha scaled by
/// `alpha`.
pub fn softened_boundary_color(color: Float4, amount: f32, alpha: f32) -> Float4 {
    let white = [1.0, 1.0, 1.0, color[3]];
    let softened: Float4 = [0, 1, 2, 3].map(|i| color[i] + (white[i] - color[i]) * amount);
    [softened[0], softened[1], softened[2], color[3] * alpha]
}

/// Road border = the fill colour darkened and made fully opaque, a border
/// of the same hue but darker, never see-through, drawn under the lighter
/// fill. The step is small and uniform across the channels, so an
/// asphalt-grey fill keeps its neutral hue in the edge (a channel-biased
/// step would tint the casing against the fill) and the edge defines the
/// street without drawing a dark net over the city.
pub fn road_casing_color(fill: Float4) -> Float4 {
    [(fill[0] - 0.13).max(0.0), (fill[1] - 0.13).max(0.0), (fill[2] - 0.13).max(0.0), 1.0]
}

/// The colour of a road class.
pub fn road_color(road_class: RoadClass, roads: &RoadLayerStyles) -> &RgbaCurve {
    match road_class {
        RoadClass::Motorway => &roads.motorway,
        RoadClass::Trunk => &roads.trunk,
        RoadClass::Primary => &roads.primary,
        RoadClass::Secondary => &roads.secondary,
        RoadClass::Tertiary => &roads.tertiary,
        RoadClass::Minor | RoadClass::Other => &roads.minor,
        RoadClass::Service => &roads.service,
        RoadClass::Path => &roads.path,
    }
}

impl ProtomapsBasemapDefaultMapStyle {
    /// The place of a colour of the palette, what a rule names.
    pub fn color(&self, color: BasemapColor) -> ColorId {
        color.id()
    }
}
