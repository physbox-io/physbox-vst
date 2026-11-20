use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    // On Linux distros where runtime libxcb-*/libX*/libjack* .so.N packages are installed without
    // unversioned -dev .so symlinks, synthesize local symlinks in OUT_DIR for the linker.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        if let Ok(out_dir) = env::var("OUT_DIR") {
            let stub_dir = PathBuf::from(&out_dir).join("linux-so-stubs");
            let _ = fs::create_dir_all(&stub_dir);
            let sys_dir = Path::new("/usr/lib/x86_64-linux-gnu");
            if let Ok(entries) = fs::read_dir(sys_dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name_str = name.to_string_lossy();
                    if !(name_str.starts_with("libxcb")
                        || name_str.starts_with("libX")
                        || name_str.starts_with("libjack"))
                    {
                        continue;
                    }
                    if let Some(so_pos) = name_str.find(".so.") {
                        let base_so = &name_str[..so_pos + 3];
                        if !sys_dir.join(base_so).exists() {
                            let dst = stub_dir.join(base_so);
                            if !dst.exists() {
                                #[cfg(unix)]
                                {
                                    let _ = std::os::unix::fs::symlink(entry.path(), &dst);
                                }
                            }
                        }
                    }
                }
            }
            println!("cargo:rustc-link-search=native={}", stub_dir.display());
        }
    }
}
