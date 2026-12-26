use std::path::PathBuf;

fn main() {
    // Compatibility shim for newer Cargo `build/<pkg>/<hash>/out` layout with `tauri-build` on
    // Windows GNU: ensure `target_dir/build` exists before `tauri_build::build()` scans it.
    if let Ok(out_dir) = std::env::var("OUT_DIR") {
        let out_path = PathBuf::from(out_dir);
        if let Some(target_dir) = out_path.ancestors().nth(3) {
            let _ = std::fs::create_dir_all(target_dir.join("build"));
        }
    }
    tauri_build::build()
}
