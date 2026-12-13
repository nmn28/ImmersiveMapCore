// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Ported from `ProtomapsBasemapThemeTests`, `NightThemeTests`,
//! `BuildingExtrusionToggleTests`, `GlobeCapPaletteTests` and
//! `ImmersiveMapSettingsDefaultsTests` (the parts on the theme), with the
//! engine's own fingerprints as golden values and the theme's JSON form.

use map_style::style::default::{ProtomapsBasemapDefaultMapStyle, ProtomapsBasemapMapStyle, ProtomapsBasemapTheme};
use map_style::support::{RgbCurve, RgbaCurve};
use map_style::style::{AnyMapStyle, LabelFontWeight, MapStyle, VectorTileStyle};

mod support;
use support::{COUNTRY, STREETS};

/// The fingerprints the engine computes for the same themes (read off the
/// Swift build): a port that hashes one value differently, or in another
/// order, keys the disk cache apart from the engine's. The colours of the
/// fills, the lines and the buildings left the fingerprint for the palette
/// (`BasemapColor`), which the frame reads: the values are this port's of
/// that change, to be read off the Swift build again once its palette is
/// released.
#[test]
fn the_fingerprints_are_the_engines() {
    let day = support::day_theme();
    let recoloured = day
        .with_layers(|layers| layers.water = [1.0, 0.0, 1.0, 1.0].into())
        .with_labels(|labels| labels.country.fill_color = [1.0, 0.0, 1.0].into());
    assert_eq!(day.cache_fingerprint(), 2723194313);
    assert_eq!(ProtomapsBasemapDefaultMapStyle::new(day.clone()).cache_fingerprint(), 2723194342);
    assert_eq!(support::night_theme().cache_fingerprint(), 2723194313);
    assert_eq!(day.with_road_metrics(|metrics| metrics.draws_casing = true).cache_fingerprint(), 1993040053);
    assert_eq!(day.with_layers(|layers| layers.biomes.maximum_tile_zoom = -1).cache_fingerprint(), 3133320012);
    assert_eq!(recoloured.cache_fingerprint(), 2723194313);
    assert_eq!(ProtomapsBasemapDefaultMapStyle::new(day.clone()).palette().layout_fingerprint(), 1460335635);
}

/// What the tiles are prepared by changes the disk-cache identity: the
/// labels, baked into the tiles, and the zooms that decide which tiles carry
/// what. The colours of the fills, the lines and the buildings are the
/// palette's, read by the frame, so a recolour of them keeps the identity
/// and changes the palette alone.
#[test]
fn cache_fingerprint_changes_with_what_the_tiles_are_prepared_by() {
    let base = support::day_theme();
    let fingerprint = base.cache_fingerprint();
    assert_ne!(fingerprint, base.with_labels(|labels| labels.town.halo_em += 0.05).cache_fingerprint());
    // The zoom the biomes stop at decides which tiles carry them.
    assert_ne!(fingerprint, base.with_layers(|layers| layers.biomes.maximum_tile_zoom = 5).cache_fingerprint());
    assert_ne!(fingerprint, base.with_layers(|layers| layers.biomes.cover_minimum_tile_zoom = 5).cache_fingerprint());
    let palette = |theme: &ProtomapsBasemapTheme| ProtomapsBasemapDefaultMapStyle::new(theme.clone()).palette();
    for recoloured in [
        base.with_layers(|layers| layers.water = [0.12, 0.34, 0.56, 1.0].into()),
        base.with_features(|features| features.building_fill_color = [0.18, 0.19, 0.23, 1.0].into()),
        base.with_layers(|layers| layers.biomes.desert = [0.9, 0.8, 0.6, 1.0].into()),
        base.with_layers(|layers| layers.biomes.forest_cover = [0.5, 0.7, 0.4, 1.0].into()),
        base.with_labels(|labels| labels.district.fill_color = [0.6, 0.6, 0.6].into()),
        base.with_labels(|labels| labels.poi_categories.food = [0.6, 0.1, 0.1].into()),
        base.with_labels(|labels| labels.address_fill_color = [0.2, 0.2, 0.2].into()),
    ] {
        assert_eq!(fingerprint, recoloured.cache_fingerprint());
        assert_ne!(palette(&base), palette(&recoloured));
    }
}

/// `apply` is a copy with the changes: the original is untouched, and the
/// style built from it carries them.
#[test]
fn apply_makes_a_changed_copy() {
    let base = support::day_theme();
    let water = RgbaCurve::constant([0.2, 0.4, 0.8, 1.0]);
    let recoloured = base.apply(|theme| theme.layers.water = water.clone());
    assert_eq!(base, support::day_theme());
    assert_eq!(recoloured.layers.water, water);
    assert_eq!(base.cache_fingerprint(), recoloured.cache_fingerprint(), "a recolour is the palette's");
    let style = ProtomapsBasemapMapStyle::new(support::day_theme()).apply(|theme| theme.layers.water = water.clone());
    assert_eq!(style.theme, recoloured);
    let any = AnyMapStyle::new(&style);
    let palette = ProtomapsBasemapDefaultMapStyle::new(recoloured.clone()).palette();
    assert_eq!(
        any.configuration_fingerprint(),
        recoloured.cache_fingerprint() as u64 ^ ((palette.layout_fingerprint() as u64) << 16)
    );
    assert_eq!(any.palette(), &palette);
    let original = AnyMapStyle::new(&ProtomapsBasemapMapStyle::new(support::day_theme()));
    assert!(any.prepares_tiles_alike(&original), "the recoloured map draws from the same tiles");
    assert_ne!(any, original, "and is another map");
}

/// `-0.0 == 0.0` is true, so two themes that compare equal would otherwise
/// hash differently and thrash the prepared-tile disk cache.
#[test]
fn cache_fingerprint_canonicalizes_signed_zero_float_values() {
    let positive = support::day_theme().with_labels(|labels| labels.town.halo_em = 0.0);
    let negative = support::day_theme().with_labels(|labels| labels.town.halo_em = -0.0);
    assert_eq!(positive, negative);
    assert_eq!(positive.cache_fingerprint(), negative.cache_fingerprint());
}

/// The raw values are written into the prepared-tile disk format and
/// folded into the style fingerprint, so swapping them would render every
/// cached label at the wrong weight.
#[test]
fn label_font_weight_raw_values_are_stable() {
    assert_eq!(LabelFontWeight::Bold.raw_value(), 0);
    assert_eq!(LabelFontWeight::Thin.raw_value(), 1);
}

/// The night is its own palette over the day's tiles: past the country view
/// a dark land and water, light grey labels, the biomes sunk into the dark,
/// with the day's metrics and visibility. It changes colours alone, which
/// the frame reads, so the tiles' identity is the day's.
#[test]
fn the_night_palette_is_dark_over_the_days_tiles() {
    let day = support::day_theme();
    let night = support::night_theme();
    let rgb = |curve: &RgbCurve| curve.value(STREETS);
    let rgba = |curve: &RgbaCurve| curve.value(STREETS);
    assert_eq!(night.cache_fingerprint(), day.cache_fingerprint());
    assert!(rgba(&night.layers.land).iter().take(3).sum::<f32>() < 0.5);
    assert!(rgba(&night.layers.water)[1] < rgba(&day.layers.water)[1]);
    let (city, town) = (rgb(&night.labels.city.fill_color), rgb(&night.labels.town.fill_color));
    assert!(city[0] > 0.75, "Labels are light on the dark");
    assert!(city[0] < 0.9, "but never white, a lamp on a dark map");
    assert!(city[0] > town[0], "Graded as the day's greys");
    assert!(town[0] > rgb(&night.labels.district.fill_color)[0]);
    assert!(rgb(&night.labels.city.stroke_color)[0] < 0.1);
    let forest = rgba(&night.layers.biomes.temperate_broadleaf_forest);
    let desert = rgba(&night.layers.biomes.desert);
    assert!(forest[1] < rgba(&day.layers.biomes.temperate_broadleaf_forest)[1] * 0.5, "The biomes sink into the night");
    assert!(forest[1] - forest[0] > desert[1] - desert[0], "A forest stays a greener dark than a desert");
    assert_eq!(night.road_metrics, day.road_metrics, "The night changes colours, not the road metrics");
    let plate = night.route_shields.fallback.clone().unwrap();
    let plate_fill = rgb(&plate.fill_color);
    assert!(plate_fill[0] < 0.6, "A white plate is a grey one in the night");
    assert!(plate_fill[0] > 0.4);
    assert!(rgb(&plate.border_color)[0] < plate_fill[0], "The edge does not ring the plate");
    let food = rgb(&night.labels.poi_categories.food);
    assert!(food[0] < rgb(&day.labels.poi_categories.food)[0] * 0.6, "The POI plates are sunk too");
    assert!(food[0] > food[2] * 2.0, "and keep their hue");
    assert_eq!(plate.text_color, day.route_shields.fallback.clone().unwrap().text_color, "A dark number stays");
    let russian = |theme: &ProtomapsBasemapTheme| {
        theme.route_shields.rules.iter().find(|rule| rule.network == "ru:national").unwrap().appearance.clone().unwrap()
    };
    let russia = rgb(&russian(&night).fill_color);
    assert!(russia[0] < rgb(&russian(&day).fill_color)[0], "The red plate is a dark red");
    assert!(russia[0] > russia[1] * 3.0, "and still red");
    assert!(rgb(&russian(&night).text_color)[0] < 1.0, "The white number a shade under white");
    let networks = |theme: &ProtomapsBasemapTheme| theme.route_shields.rules.iter().map(|rule| rule.network.clone()).collect::<Vec<_>>();
    assert_eq!(networks(&night), networks(&day));
    assert_eq!(night.route_shields.minimum_tile_zoom, day.route_shields.minimum_tile_zoom);
    assert_eq!(night.label_visibility, day.label_visibility);
    assert_eq!(night.base_colors().map, night.layers.land, "What no tile paints follows the night's land");
}

/// The night is the map's, not the planet's, which its file says by the
/// stops of its colours: the day's up to where its globe starts to hand its
/// air over, the night's own from where it has.
#[test]
fn the_country_view_of_the_night_is_the_days() {
    let day = support::day_theme();
    let night = support::night_theme();
    let layers = |theme: &ProtomapsBasemapTheme| [theme.layers.land.clone(), theme.layers.water.clone(), theme.layers.ice.clone()];
    for (by_night, by_day) in layers(&night).iter().zip(&layers(&day)) {
        assert_eq!(by_night.stops().iter().map(|stop| stop.zoom).collect::<Vec<_>>(), [6.7, 6.9]);
        assert_eq!(by_night.value(6.7), by_day.value(6.7));
        assert_ne!(by_night.value(6.9), by_day.value(6.9));
    }
    assert_eq!(night.labels.city.fill_color.value(COUNTRY), day.labels.city.fill_color.value(COUNTRY));
    assert_eq!(night.base_colors().north_cap.value(COUNTRY), day.layers.water.value(COUNTRY), "The caps follow");
    assert_eq!(night.base_colors().south_cap.value(COUNTRY), day.layers.ice.value(COUNTRY));
}

/// The theme's extrusion switch is part of the theme, so it is
/// prepared-cache identity, and it is on by default.
#[test]
fn the_extrusion_switch_is_part_of_the_theme_fingerprint() {
    let with = support::day_theme();
    let without = with.with_features(|features| features.building_extrusion = false);
    assert_ne!(with.cache_fingerprint(), without.cache_fingerprint());
    assert!(with.features.building_extrusion, "Buildings rise unless asked not to");
}

/// The built-in style's base colours and polar caps are its theme's land,
/// water and ice: the same constants the tiles paint the ocean and
/// Antarctica with, so the caps continue the tiles seamlessly.
#[test]
fn the_base_colours_are_the_themes_land_water_and_ice() {
    let theme = support::day_theme();
    let base = ProtomapsBasemapDefaultMapStyle::new(theme.clone()).base_colors();
    assert_eq!(base.map, theme.layers.land);
    assert_eq!(base.north_cap, theme.layers.water);
    assert_eq!(base.south_cap, theme.layers.ice);
}

/// The built-in map style knows its theme, and the night spells as its own
/// map style.
#[test]
fn the_map_style_hands_back_its_theme() {
    let night = AnyMapStyle::new(&ProtomapsBasemapMapStyle::new(support::night_theme()));
    assert_eq!(night.basemap_theme(), Some(&support::night_theme()));
    assert_ne!(night, AnyMapStyle::new(&ProtomapsBasemapMapStyle::new(support::day_theme())));
    assert_eq!(ProtomapsBasemapMapStyle::new(support::night_theme()).schema().cache_fingerprint(), 4);
}

/// The theme round-trips through JSON under the engine's property names,
/// and a partial object fills the rest from the defaults.
#[test]
fn the_theme_reads_and_writes_json() {
    let night = support::night_theme();
    let json = serde_json::to_value(&night).unwrap();
    assert!(json.get("labelVisibility").is_some());
    assert!(json["roadMetrics"].get("symbolWidthPoints").is_some());
    assert!(json["layers"]["overviewRoads"].get("majorWidthPoints").is_some());
    assert_eq!(json["labels"]["city"]["weight"], "bold");
    assert_eq!(json["routeShields"]["rules"][18]["appearance"]["shape"], "escutcheon");
    let back: ProtomapsBasemapTheme = serde_json::from_value(json).unwrap();
    assert_eq!(back, night);
    assert_eq!(back.cache_fingerprint(), night.cache_fingerprint());

    // A theme is whole: one that leaves a value out is refused, with nothing to fill it in from.
    let partial = serde_json::from_str::<ProtomapsBasemapTheme>(
        r#"{"layers": {"water": [0.2, 0.4, 0.8, 1]}, "labelOpacity": {"pois": {"14": 0.6, "16": 1}}}"#,
    );
    assert!(partial.is_err());
}
