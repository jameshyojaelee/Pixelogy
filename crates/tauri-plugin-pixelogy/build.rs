const COMMANDS: &[&str] = &[
    "open_image_path",
    "unload_asset",
    "get_pyramid_levels",
    "sniff_image_path",
    "list_synthetic_fixtures",
    "load_synthetic_fixture",
    "get_privacy_tier",
    "set_privacy_tier",
    "flush_caches",
    "get_runtime_info",
];

fn main() {
    tauri_plugin::Builder::new(COMMANDS).build();
}
