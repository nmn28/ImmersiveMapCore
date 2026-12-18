// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

use serde::{Deserialize, Serialize};

use crate::style::{
    BaseColors, Hillshade, LabelFontWeight, LabelOpacity, TerrainOcclusion, TreeFillStyle, TreeKind, TreePalette,
    TreePointStyle,
};
use crate::style::default::RouteShields;
use crate::support::{RgbCurve, RgbaCurve};

/// The look of the built-in style (the Protomaps basemap) as plain values:
/// the colour of every layer and road class, the building fill, the label
/// appearances and which labels show, and the route signs. Every value is
/// the style file's (`mapStyle.theme` of an .imstyle file): the theme has no
/// value of its own, and an app recolours the map by changing a field of the
/// theme its file holds, never the layer logic (`apply`).
///
/// Colours are RGBA in 0...1, each a curve of the camera zoom (`RgbaCurve`):
/// one colour at every zoom, or stops it runs between. They follow the zoom
/// alone and know nothing of the globe. The colours of the fills, the lines,
/// the buildings, the labels and the route signs are the style's palette (`BasemapColor`), which the frame reads: a change
/// of them recolours an open map at once, with no tile prepared again,
/// unless it makes a colour opaque or translucent. Every other value feeds
/// the cache fingerprint, so a change rebakes the prepared tiles by itself,
/// but the hillshade, the terrain occlusion, the label opacity and the tree
/// palette, which are drawn at frame time and baked into nothing.
///
/// The theme is the serde entry point the browser configures the built-in
/// style with: JSON field names are the engine's property names in camel
/// case (`labelVisibility`, `roadMetrics`, `routeShields`), the shape a style
/// file's settings have (`map_style_file::to_engine_json`). Every field is
/// read: a theme that leaves one out is refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProtomapsBasemapTheme {
    pub labels: LabelStyles,
    pub label_visibility: LabelVisibility,
    pub layers: LayerStyles,
    pub features: FeatureStyles,
    pub road_metrics: RoadMetrics,
    pub route_shields: RouteShields,
    /// How the slopes are shaded where the ground relief stands.
    pub hillshade: Hillshade,
    /// How the ground is darkened where the terrain hides the sky, where
    /// the ground relief stands.
    pub terrain_occlusion: TerrainOcclusion,
    /// How opaque the names and the POIs are by the zoom, a factor over
    /// each label's own opacity. Drawn at frame time, so a change re-parses
    /// nothing.
    pub label_opacity: LabelOpacity,
}

/// How one class of label looks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LabelAppearance {
    pub fill_color: RgbCurve,
    pub stroke_color: RgbCurve,
    /// Halo width as a fraction of the em, so it tracks the text size.
    pub halo_em: f32,
    /// Em size in layout points, not device pixels: the engine multiplies
    /// by the display's pixels-per-point at render time, so a value here
    /// reads at the same physical size on a 2x desktop display and a 3x
    /// phone.
    pub size_points: f32,
    pub weight: LabelFontWeight,
    /// Whether the label is set in capitals.
    pub uppercased: bool,
    /// How far the letters are grown past the font's outline, in layout
    /// points (`LabelTextStyle::embolden_points`).
    pub embolden_points: f32,
    /// Extra room after every letter, in ems
    /// (`LabelTextStyle::letter_spacing_em`): the tracking of a name spaced
    /// out over the land it names.
    pub letter_spacing_em: f32,
    /// The opacity of the label, fill and halo alike
    /// (`LabelTextStyle::opacity`): 1 solid, less lets the map show through
    /// a name laid over it.
    pub opacity: f32,
    /// How softly the halo ends (`LabelTextStyle::halo_softness`): the
    /// share of its width over which it fades out into the map, 0 a halo
    /// solid to its edge.
    pub halo_softness: f32,
}

/// The appearance of every class of label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LabelStyles {
    pub city: LabelAppearance,
    pub town: LabelAppearance,
    /// The districts of a city: its neighbourhoods and the larger quarters
    /// they make up, and the places smaller than a town (a village, a
    /// hamlet, a named square).
    pub district: LabelAppearance,
    /// A country's name: the name of a land, not of a point, so in the day's file
    /// it is set apart from the places in it, in spaced capitals above
    /// every city's size.
    pub country: LabelAppearance,
    /// A region's name (a state, a province, a land): under the country's,
    /// in the same manner, above a city's.
    pub region: LabelAppearance,
    pub poi: LabelAppearance,
    pub water: LabelAppearance,
    pub road: LabelAppearance,
    /// The plates of the POI icons, one colour per category of place
    /// (`PoiCategoryColors`). A POI of no category wears `poi`'s fill.
    pub poi_categories: PoiCategoryColors,
    /// The fill of a house number: `poi`'s appearance otherwise, two points
    /// smaller and thin, in this grey, so a number reads as a detail of the
    /// street and not as a place.
    pub address_fill_color: RgbCurve,
}

/// The colours of the POI icons' plates, one per category of place, RGB in
/// `0...1`: the icon stands white on the plate, and the POI's name is set
/// in the same colour. The categories are the built-in style's reading of
/// the basemap's POI kinds (`ProtomapsBasemapDefaultMapStyle::poi_category_color`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoiCategoryColors {
    /// Restaurants and fast food.
    pub food: RgbCurve,
    /// Cafés and bakeries.
    pub coffee: RgbCurve,
    /// Bars, pubs and clubs.
    pub bar: RgbCurve,
    /// Shops and markets.
    pub shop: RgbCurve,
    /// Hotels and hostels.
    pub hotel: RgbCurve,
    /// Hospitals, pharmacies and clinics.
    pub health: RgbCurve,
    /// Schools, universities and libraries.
    pub education: RgbCurve,
    /// Museums, theatres and attractions.
    pub culture: RgbCurve,
    /// Parks, gardens and sports grounds.
    pub leisure: RgbCurve,
    /// Stations, stops, fuel and parking.
    pub transport: RgbCurve,
    /// Offices and public services.
    pub civic: RgbCurve,
    /// Places of worship.
    pub worship: RgbCurve,
}

/// The zoom a POI category waits for, whatever the basemap ranks the POI
/// at. The categories not named here follow the basemap alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoiCategoryZooms {
    /// Universities, colleges and institutes: many, large and named at
    /// length, so they would crowd out the landmarks at z13.
    pub campus: i32,
    /// Shops, other than malls, department stores and markets.
    pub shop: i32,
    /// The street-level services: post and parcel offices, banks and cash
    /// machines, pharmacies, clinics and doctors, schools and
    /// kindergartens, offices of the state, embassies, police and fire
    /// stations, public toilets, fuel and charging.
    pub service: i32,
    /// The pieces of transit: stops, platforms, metro entrances, taxi
    /// ranks, parking and bike docks. The stations themselves follow the
    /// basemap.
    pub transit_detail: i32,
}

/// A POI category that waits for a zoom of its own, see
/// `PoiCategoryZooms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoiCategory {
    Campus,
    Shop,
    Service,
    TransitDetail,
}

impl PoiCategoryZooms {
    pub fn zoom(&self, category: PoiCategory) -> i32 {
        match category {
            PoiCategory::Campus => self.campus,
            PoiCategory::Shop => self.shop,
            PoiCategory::Service => self.service,
            PoiCategory::TransitDetail => self.transit_detail,
        }
    }
}

/// Zoom thresholds that decide whether a label class is drawn at all (as
/// opposed to `LabelStyles`, which only decides how a drawn label looks).
///
/// The day's file has a density curve, not a filter: a city centre reads at
/// every zoom instead of drowning in names. A POI shows from the zoom the
/// basemap ranks it at (its `min_zoom`), so the landmarks, the parks and
/// the metro lead at z13 and z14, and the restaurants, cafés and shops come
/// in at z16 and z17. On top of that, the categories that help only someone
/// standing in the street (post offices, cash machines, clinics, schools,
/// stops and entrances, parking, named plots without a symbol) wait for the
/// street zooms, and so do the house numbers and the longest names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LabelVisibility {
    /// Minimum camera zoom from which icon-less POIs (offices, companies,
    /// and other categories outside the set of recognized icons) are drawn.
    /// POIs with an icon draw from the regular threshold, so overview zooms
    /// keep only icon POIs while the dense scatter of text-only labels kicks
    /// in deeper. Read only when `poi_requires_icon` is false, since
    /// otherwise icon-less POIs are not drawn at any zoom.
    pub poi_iconless_minimum_zoom: i32,
    /// Minimum camera zoom from which any POI label (icon or icon-less) is
    /// drawn, applied on top of the rank-derived thresholds. The day's 0
    /// keeps the rank behavior. A value above the camera's maximum zoom
    /// hides POIs entirely (useful for clean cinematic footage).
    pub poi_minimum_zoom: i32,
    /// Whether a POI needs an icon to be labelled at all.
    ///
    /// A category the icon set does not recognize (an office, a company, a
    /// monument, a named building) has nothing to draw but its name, and
    /// those names are the bulk of a city centre's POIs: bare text over the
    /// buildings, in the type size of a landmark, saying nothing about what
    /// the place is. The day's file draws their names alone, without an icon,
    /// from `poi_iconless_minimum_zoom` on. Set to true to leave them out
    /// altogether.
    pub poi_requires_icon: bool,
    /// Whether a POI waits for the zoom the basemap ranks it at, its
    /// `min_zoom`. Off, every POI a tile ships competes from the tile's own
    /// zoom, and only the collisions thin them out.
    pub poi_follows_source_minimum_zoom: bool,
    /// The zooms whole POI categories wait for.
    pub poi_category_minimum_zoom: PoiCategoryZooms,
    /// A POI whose name runs past `poi_long_name_character_count`
    /// characters waits for this zoom: a name that wraps to three lines is
    /// a block of text, not a label, until the map has room for it.
    pub poi_long_name_minimum_zoom: i32,
    pub poi_long_name_character_count: i32,
    /// Minimum camera zoom of the house numbers.
    pub address_minimum_zoom: i32,
    /// The camera zoom a country's name goes away at: shown below it,
    /// hidden from it on. The basemap ships the names of the countries into
    /// the street zooms, where a name that stands for the whole land reads
    /// as one more town among the towns. The day's file keeps it to the views
    /// that hold a country, below zoom 8.
    pub country_maximum_zoom: i32,
    /// The camera zoom a region's name goes away at, as
    /// `country_maximum_zoom`: a state or a province is read a couple of
    /// zooms deeper than its country.
    pub region_maximum_zoom: i32,
    /// Whether the local detail, the icon-less POIs (a memorial, an office,
    /// a ticket window) and the house numbers, shows only near the camera
    /// (`PointLabelStyle::is_local`): in the three by three tiles around
    /// the look-at tile, and there within the settings' local detail
    /// distance of the camera. They are what one reads standing next to
    /// them, and on a tilted map the street beyond would fill with small
    /// text saying nothing at that distance. Off, they show wherever their
    /// zoom lets them. Baked into the prepared tiles, so a change re-parses
    /// them.
    pub local_detail_in_look_at_tile_only: bool,
}

/// The road classes the style draws, the tiers it folds the Protomaps
/// `roads` layer's `kind` and `kind_detail` into: a `highway` is a
/// motorway, a `major_road` is a trunk, primary, secondary or tertiary by
/// its detail, a `minor_road` is minor or service, a `path` is a path.
/// `Other` stands for every road the style draws without naming its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoadClass {
    Motorway,
    Trunk,
    Primary,
    Secondary,
    Tertiary,
    Minor,
    Service,
    Path,
    Other,
}

impl RoadClass {
    pub const ALL: [RoadClass; 9] = [
        RoadClass::Motorway,
        RoadClass::Trunk,
        RoadClass::Primary,
        RoadClass::Secondary,
        RoadClass::Tertiary,
        RoadClass::Minor,
        RoadClass::Service,
        RoadClass::Path,
        RoadClass::Other,
    ];
}

/// One colour per road class, plus the rail, the casing and the paint on
/// the asphalt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoadLayerStyles {
    pub motorway: RgbaCurve,
    pub trunk: RgbaCurve,
    pub primary: RgbaCurve,
    pub secondary: RgbaCurve,
    pub tertiary: RgbaCurve,
    pub minor: RgbaCurve,
    pub service: RgbaCurve,
    pub path: RgbaCurve,
    pub rail: RgbaCurve,
    /// The paint on the asphalt: the arrows of a one-way street. Fully
    /// opaque, since two overlapping quads of a translucent colour composite
    /// twice and stamp a denser patch.
    pub marking: RgbaCurve,
}

/// One value per road class (`RoadClass`), `other` standing for every road
/// the style draws without naming its class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoadClassValues<T> {
    pub motorway: T,
    pub trunk: T,
    pub primary: T,
    pub secondary: T,
    pub tertiary: T,
    pub minor: T,
    pub service: T,
    pub path: T,
    pub other: T,
}

impl<T: Copy> RoadClassValues<T> {
    /// The value of a road class.
    pub fn value(&self, road_class: RoadClass) -> T {
        match road_class {
            RoadClass::Motorway => self.motorway,
            RoadClass::Trunk => self.trunk,
            RoadClass::Primary => self.primary,
            RoadClass::Secondary => self.secondary,
            RoadClass::Tertiary => self.tertiary,
            RoadClass::Minor => self.minor,
            RoadClass::Service => self.service,
            RoadClass::Path => self.path,
            RoadClass::Other => self.other,
        }
    }

    /// Every value, in the classes' order.
    pub fn all(&self) -> [T; 9] {
        [
            self.motorway,
            self.trunk,
            self.primary,
            self.secondary,
            self.tertiary,
            self.minor,
            self.service,
            self.path,
            self.other,
        ]
    }
}

/// How wide the roads of the street era draw and from where, as opposed to
/// `RoadLayerStyles`, which is only their colours.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoadMetrics {
    /// The width of a class as a symbol, in points: what it draws at on
    /// screen from `symbol_zoom` up to `world_lock_zoom`.
    pub symbol_width_points: RoadClassValues<f32>,
    /// The width of a class over a country view, in points: what it draws
    /// at up to `overview_zoom`. Between `overview_zoom` and `symbol_zoom`
    /// the width grows from this to `symbol_width_points` by the same ratio
    /// per zoom level, continuous in camera zoom, so a road never steps in
    /// width, neither with the camera nor when the engine swaps the tile
    /// level serving it.
    pub overview_width_points: RoadClassValues<f32>,
    /// The camera zoom up to which a road is its overview stroke.
    pub overview_zoom: f32,
    /// The camera zoom from which a road is its full symbol.
    pub symbol_zoom: f32,
    /// The opacity of the overview stroke. It grows to one along with the
    /// width, by `symbol_zoom`. One in the day's file: a road is opaque at every
    /// zoom, which is what lets the engine shade each of its pixels once,
    /// with no blending. Below one the stroke is a veil that lets the
    /// ground colours stay the picture over a country view, and the roads
    /// blend until `symbol_zoom`.
    pub overview_opacity: f32,
    /// The camera zoom from which a road's width is fixed on the ground
    /// instead of on screen. Up to it a road is a symbol of
    /// `symbol_width_points`. Past it the road keeps the ground width the
    /// symbol had at this zoom, so it doubles on screen with every zoom
    /// level, like the blocks and the buildings around it, and never thins
    /// into a hairline at street level. The handover is continuous in
    /// camera zoom. Zero keeps every road a symbol at every zoom.
    pub world_lock_zoom: f32,
    /// Whether the automobile roads wear a casing: an outline a point wide
    /// on each side of a road's symbol that eases in at street zoom, and
    /// the kerb of a measured junction surface. Off in the day's file: the roads
    /// read as one sheet of asphalt against the ground, and an outline
    /// around every street turns the sheet back into separate ribbons.
    pub draws_casing: bool,
    /// The tile zoom a class first draws at. The style draws what the tiles
    /// carry from this zoom on. The day's file has 0 for every class, so a road
    /// shows from the first tile the Protomaps basemap ships it in
    /// (motorways from z4, trunks from z6, primaries from z7, secondaries
    /// from z10, the minor network from z12).
    pub minimum_tile_zoom: RoadClassValues<i32>,
}

/// The biomes of the globe's overview: the colour of each of the fourteen
/// biomes of RESOLVE Ecoregions 2017 the engine lays into the tiles of the
/// overview zooms, the tones the tiles' own land cover draws over them in,
/// and the zooms of both. A biome is a region of one climate and
/// vegetation, so the palette is a physical atlas's: the forests in the
/// greens, deepest in the tropics and bluest in the taiga, the grasslands
/// and the savannas in the pale yellow-greens, the deserts alone in the
/// sand, the tundra in a grey-green a step off the ice. Everything that
/// grows is a green, so a cream on the map is dry ground and nothing else.
/// Every value is baked into the prepared tiles, so a change re-parses
/// them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BiomeStyles {
    /// `tropical_moist_forest`: the Amazon, the Congo, Southeast Asia.
    pub tropical_moist_forest: RgbaCurve,
    /// `tropical_dry_forest`: the deciduous forests of India, Mexico, the
    /// Chaco.
    pub tropical_dry_forest: RgbaCurve,
    /// `tropical_conifer_forest`: the pine forests of Mexico and the
    /// Caribbean.
    pub tropical_conifer_forest: RgbaCurve,
    /// `temperate_broadleaf_forest`: Europe, the eastern United States,
    /// East Asia.
    pub temperate_broadleaf_forest: RgbaCurve,
    /// `temperate_conifer_forest`: the Rockies, the Cascades, the Alps,
    /// Siberia's south.
    pub temperate_conifer_forest: RgbaCurve,
    /// `boreal_forest`: the taiga of Canada, Scandinavia and Siberia.
    pub boreal_forest: RgbaCurve,
    /// `tropical_grassland`: the savannas of Africa, the Cerrado, northern
    /// Australia.
    pub tropical_grassland: RgbaCurve,
    /// `temperate_grassland`: the prairies, the pampas, the steppes.
    pub temperate_grassland: RgbaCurve,
    /// `flooded_grassland`: the Pantanal, the Sudd, the Okavango.
    pub flooded_grassland: RgbaCurve,
    /// `montane_grassland`: the Tibetan plateau, the Andean puna, the
    /// Ethiopian highlands.
    pub montane_grassland: RgbaCurve,
    /// `tundra`: the Arctic coasts, the Antarctic shore, the high north.
    pub tundra: RgbaCurve,
    /// `mediterranean_scrub`: the Mediterranean, California, the Cape,
    /// southwest Australia.
    pub mediterranean_scrub: RgbaCurve,
    /// `desert`: the Sahara, Arabia, Central Asia, the Australian outback.
    pub desert: RgbaCurve,
    /// `mangrove`: the tropical tidal forests.
    pub mangrove: RgbaCurve,
    /// The forests of the tiles' own land cover and land use drawn over the
    /// biomes, from `cover_minimum_tile_zoom`: a step darker than the
    /// forest biomes, so a wood reads on them.
    pub forest_cover: RgbaCurve,
    /// The fields drawn over the biomes: the hue of the temperate forest
    /// biomes they mostly lie on, a shade lighter (the same hue and chroma,
    /// the lightness up by a twentieth), so a plain reads as open land on a
    /// wooded biome and the greens layer in one tone, the biome, the fields
    /// on it, the woods on both. Not a wheat, which stood in one row with
    /// the deserts and made France read as the Sahara, and not a yellower
    /// green, which cut the fields out of the map instead of laying them on
    /// it.
    pub farmland_cover: RgbaCurve,
    /// The bare ground (the basemap's `barren`, the sand and the rock of
    /// the land use) drawn over the biomes: the sand.
    pub barren_cover: RgbaCurve,
    /// The deepest tile zoom the biomes draw at, 7 in the day's file, the last
    /// zoom the basemap ships its land cover for. Through it the biomes
    /// paint the land in place of the tiles' own land cover and land use,
    /// which draw over them from `cover_minimum_tile_zoom`, and the biomes
    /// fade out with the land cover over camera zoom 7 to 8, where the
    /// street map's land tone and land use take over. The overview archive
    /// goes to tile zoom 7, so a deeper zoom draws no biomes. A lower zoom
    /// hands the land to the source's land cover earlier, and a negative
    /// zoom never draws the biomes.
    pub maximum_tile_zoom: i32,
    /// The tile zoom from which the tiles' own forests, fields, bare
    /// ground, wetlands and ice draw over the biomes, in the cover tones
    /// above, 2 in the day's file. Under it the globe is the biomes alone, with the
    /// ice and the cities: a region of one climate in one tone. From it the
    /// cover gives the ground its structure, the fields against the woods,
    /// and the holes between the land cover's raster-derived blobs show the
    /// biome instead of bare land.
    pub cover_minimum_tile_zoom: i32,
    /// How many camera zooms the cover takes to come in over the biomes
    /// from `cover_minimum_tile_zoom`, 1 in the day's file: the forests, the
    /// fields and the bare ground of the first cover tiles fade in with the
    /// camera over that span rather than appearing whole at the zoom, a
    /// fixed fade by the camera's zoom, not an animation. Zero shows them
    /// whole from the zoom. A span longer than one zoom fades the tiles of
    /// the next zooms too, while the camera is within it.
    pub cover_fade_in_zooms: f32,
}

/// The road network of the globe's overview: the Natural Earth 1:10m roads
/// the engine lays into the tiles of the overview zooms (layer `road`) in
/// place of the basemap's own roads, which at those zooms are the motorways
/// alone, a few pieces in most of the world, since the trunks arrive at
/// tile zoom 6. The network is one continuous line per road, ranked 3
/// (continental) to 7 (regional), and draws through `maximum_tile_zoom`,
/// where the basemap's trunks take over. The roads of the map's own tiles
/// are hidden through that zoom. The colours are read by the frame, every
/// other value is baked into the prepared tiles, so a change of it re-parses
/// them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverviewRoadStyles {
    /// The main roads, rank up to `major_maximum_rank`: the yellow of an
    /// atlas's highways over the painted land.
    pub major: RgbaCurve,
    /// The rest of the network, thinner and paler.
    pub minor: RgbaCurve,
    pub major_width_points: f32,
    pub minor_width_points: f32,
    /// The last rank that draws as a main road, 4 in the day's file: the
    /// continental routes and the first regional ones.
    pub major_maximum_rank: i32,
    /// The last tile zoom the network draws at, 5 in the day's file, the zoom
    /// before the basemap ships its trunks. The archive carries the roads
    /// through tile zoom 5, so a higher value shows nothing more.
    pub maximum_tile_zoom: i32,
}

/// The trees the street zooms' greenery grows (`TreeFillStyle`): the
/// engine's tree model stood over the fills, each kind at its own spacing
/// and height, `None` for a kind that grows none. When they draw is the
/// settings'. Baked into the prepared tiles, so a change re-parses them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeStyles {
    /// The trees of a wood or a forest (`landuse` forest and wood): a close
    /// stand, the crowns touching.
    pub wood: Option<TreeFillStyle>,
    /// The trees of the parks, the gardens, the cemeteries and the
    /// reserves: scattered, with lawn between them.
    pub park: Option<TreeFillStyle>,
    /// The trees the data maps one by one, at their points (the basemap's
    /// `pois` of kind `tree`, OpenStreetMap's `natural=tree`): the street
    /// trees, the trees of a square. `None` plants none.
    pub mapped: Option<TreePointStyle>,
    /// The colours of the broadleaf tree (`TreePalette`), the tree of the
    /// temperate lands. Drawn at frame time, as the other trees' are: a
    /// change needs no re-parse.
    pub palette: TreePalette,
    /// The colours of the palm, the tree of the deserts and, among broadleaf
    /// trees, of the tropics.
    pub palm_palette: TreePalette,
    /// The colours of the conifer, the tree of the northern and the mountain
    /// forests.
    pub conifer_palette: TreePalette,
    /// The colours of the umbrella pine, the tree of the Mediterranean lands.
    pub umbrella_pine_palette: TreePalette,
    /// The colours of the acacia, the tree of the savannas.
    pub acacia_palette: TreePalette,
}

impl TreeStyles {
    /// Every baked value in a fixed order, for the fingerprint: a kind that
    /// grows none contributes zeros. The palettes are not among them.
    pub fn fingerprint_components(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(11);
        for style in [self.wood, self.park] {
            match style {
                Some(style) => out.extend([
                    style.spacing_metres,
                    style.minimum_height_metres,
                    style.maximum_height_metres,
                    style.road_clearance_metres,
                ]),
                None => out.extend([0.0; 4]),
            }
        }
        match self.mapped {
            Some(mapped) => {
                out.extend([mapped.minimum_height_metres, mapped.maximum_height_metres, mapped.crown_clearance_metres])
            }
            None => out.extend([0.0; 3]),
        }
        out
    }
}

/// The colours of the ground, the boundaries and the roads, with the
/// overview's biomes and road network and the trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerStyles {
    pub land: RgbaCurve,
    pub water: RgbaCurve,
    pub wood: RgbaCurve,
    pub grass: RgbaCurve,
    pub farmland: RgbaCurve,
    pub ice: RgbaCurve,
    pub sand: RgbaCurve,
    pub wetland: RgbaCurve,
    pub residential: RgbaCurve,
    pub industrial: RgbaCurve,
    pub boundary: RgbaCurve,
    pub aeroway: RgbaCurve,
    pub roads: RoadLayerStyles,
    /// The biomes of the globe's overview, over the land of the overview
    /// zooms in place of the land cover (`BiomeStyles`).
    pub biomes: BiomeStyles,
    /// The road network of the globe's overview (`OverviewRoadStyles`).
    pub overview_roads: OverviewRoadStyles,
    /// The trees of the street zooms' woods and parks (`TreeStyles`).
    pub trees: TreeStyles,
}

/// The buildings and what stands on them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureStyles {
    pub building_fill_color: RgbaCurve,
    /// Whether buildings rise out of their footprints on the flat map. Off,
    /// every footprint stays a flat fill in the building colour, the way
    /// buildings draw on the globe. Baked into the prepared tiles, so a
    /// change re-parses them, like any other theme change.
    pub building_extrusion: bool,
    /// Whether the POIs and the house numbers inside an extruded building
    /// belong to it: the POI naming the building itself (a hotel, a mall,
    /// the same OSM element as the building) stands on its roof, the way a
    /// skyscraper's name sits on its top, and the places inside it stay on
    /// the ground but are never hidden by the building they are in, only by
    /// the buildings in front of it. Off, every label stays on the ground
    /// and any building can hide it. Baked into the prepared tiles, so a
    /// change re-parses them.
    pub labels_stand_on_roofs: bool,
    /// The radius, in metres, an extruded building's edges are rounded by
    /// (`ExtrusionStyle::edge_radius`): the corners of its footprint and
    /// the rim of its roof, so the blocks read soft rather than as sharp
    /// boxes. Zero keeps the boxes. Baked into the prepared tiles, so a
    /// change re-parses them.
    pub building_edge_radius: f32,
}

impl ProtomapsBasemapTheme {
    /// The colours of a kind of tree (`TreeStyles`).
    pub fn tree_palette(&self, kind: TreeKind) -> TreePalette {
        let trees = &self.layers.trees;
        match kind {
            TreeKind::Broadleaf => &trees.palette,
            TreeKind::Palm => &trees.palm_palette,
            TreeKind::Conifer => &trees.conifer_palette,
            TreeKind::UmbrellaPine => &trees.umbrella_pine_palette,
            TreeKind::Acacia => &trees.acacia_palette,
        }
        .clone()
    }

    /// What no tile paints, from the same palette: the land where no tile
    /// has arrived, the water past the northern rim, the ice past the
    /// southern one.
    pub fn base_colors(&self) -> BaseColors {
        BaseColors {
            map: self.layers.land.clone(),
            north_cap: self.layers.water.clone(),
            south_cap: self.layers.ice.clone(),
        }
    }

    /// A copy with the changes the closure makes: the way to state a theme
    /// as a style file's with a few differences.
    pub fn apply(&self, change: impl FnOnce(&mut ProtomapsBasemapTheme)) -> ProtomapsBasemapTheme {
        let mut copy = self.clone();
        change(&mut copy);
        copy
    }

    pub fn with_labels(&self, update: impl FnOnce(&mut LabelStyles)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.labels))
    }

    pub fn with_label_visibility(&self, update: impl FnOnce(&mut LabelVisibility)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.label_visibility))
    }

    pub fn with_layers(&self, update: impl FnOnce(&mut LayerStyles)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.layers))
    }

    pub fn with_features(&self, update: impl FnOnce(&mut FeatureStyles)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.features))
    }

    pub fn with_road_metrics(&self, update: impl FnOnce(&mut RoadMetrics)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.road_metrics))
    }

    pub fn with_route_shields(&self, update: impl FnOnce(&mut RouteShields)) -> ProtomapsBasemapTheme {
        self.apply(|theme| update(&mut theme.route_shields))
    }

    /// FNV-1a over everything of the theme the prepared tiles are made by,
    /// so a change of it changes their disk-cache identity. The colours of
    /// the fills, the lines and the buildings are not part of it: they are
    /// the palette's (`BasemapColor`), which the frame reads, so a recolour
    /// of them draws from the tiles already prepared. The labels' colours
    /// are baked into the tiles and are part of it. A negative zero hashes
    /// as zero, so two themes that compare equal hash alike.
    pub fn cache_fingerprint(&self) -> u32 {
        let mut hash: u64 = 1469598103934665603;
        for value in self.fingerprint_components() {
            let bits = if value == 0.0 { 0.0f32.to_bits() } else { value.to_bits() };
            for byte in bits.to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(1099511628211);
            }
        }
        let folded = (hash as u32) ^ ((hash >> 32) as u32);
        if folded == 0 { 1 } else { folded }
    }

    fn fingerprint_components(&self) -> Vec<f32> {
        let mut out: Vec<f32> = Vec::with_capacity(1024);
        fn add_appearance(out: &mut Vec<f32>, appearance: &LabelAppearance) {
            out.extend([
                appearance.halo_em,
                appearance.size_points,
                appearance.weight.raw_value() as f32,
                if appearance.uppercased { 1.0 } else { 0.0 },
                appearance.embolden_points,
                appearance.letter_spacing_em,
                appearance.opacity,
                appearance.halo_softness,
            ]);
        }
        let layers = &self.layers;
        // The zoom the biomes stop at decides which tiles carry them at
        // all, and the cover zoom which tiles draw the cover over them.
        out.push(layers.biomes.maximum_tile_zoom as f32);
        out.push(layers.biomes.cover_minimum_tile_zoom as f32);
        out.push(layers.biomes.cover_fade_in_zooms);
        // The overview's road network, baked into the same tiles.
        out.extend([
            layers.overview_roads.major_width_points,
            layers.overview_roads.minor_width_points,
            layers.overview_roads.major_maximum_rank as f32,
            layers.overview_roads.maximum_tile_zoom as f32,
        ]);
        // The trees are placed at parse time over the fills that grow them.
        out.extend(layers.trees.fingerprint_components());
        out.push(if self.features.building_extrusion { 1.0 } else { 0.0 });
        out.push(if self.features.labels_stand_on_roofs { 1.0 } else { 0.0 });
        out.push(self.features.building_edge_radius);
        let labels = &self.labels;
        for appearance in
            [&labels.city, &labels.town, &labels.district, &labels.country, &labels.region, &labels.poi, &labels.water, &labels.road]
        {
            add_appearance(&mut out, appearance);
        }
        // The labels' colours, the POIs' plates and the house numbers' are
        // the palette's, read by the frame.
        // Not palette values, but they change which labels are drawn, so
        // they must participate in the disk-cache identity.
        let visibility = &self.label_visibility;
        out.push(visibility.poi_iconless_minimum_zoom as f32);
        out.push(visibility.poi_minimum_zoom as f32);
        out.push(if visibility.poi_requires_icon { 1.0 } else { 0.0 });
        out.push(if visibility.poi_follows_source_minimum_zoom { 1.0 } else { 0.0 });
        out.extend(
            [
                visibility.poi_category_minimum_zoom.campus,
                visibility.poi_category_minimum_zoom.shop,
                visibility.poi_category_minimum_zoom.service,
                visibility.poi_category_minimum_zoom.transit_detail,
                visibility.poi_long_name_minimum_zoom,
                visibility.poi_long_name_character_count,
                visibility.address_minimum_zoom,
                visibility.country_maximum_zoom,
                visibility.region_maximum_zoom,
            ]
            .map(|value| value as f32),
        );
        out.push(if visibility.local_detail_in_look_at_tile_only { 1.0 } else { 0.0 });
        // The road metrics are baked into the tiles' line styles and decide
        // which classes a tile carries at all.
        let metrics = &self.road_metrics;
        out.extend(metrics.symbol_width_points.all());
        out.extend(metrics.overview_width_points.all());
        out.extend([metrics.overview_zoom, metrics.symbol_zoom, metrics.overview_opacity]);
        out.push(metrics.world_lock_zoom);
        out.push(if metrics.draws_casing { 1.0 } else { 0.0 });
        out.extend(metrics.minimum_tile_zoom.all().map(|value| value as f32));
        // The route signs are baked into the tiles as labels.
        out.extend(self.route_shields.fingerprint_components());
        out
    }
}
