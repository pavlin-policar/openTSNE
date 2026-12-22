//! Compiles the C sources that openTSNE vendors, with the kernels that `_h2.pyx` holds.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

fn main() {
    let repo = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let vendor = repo.join("openTSNE/dependencies/h2pack");
    let pyx = repo.join("openTSNE/_h2.pyx");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    for path in [&vendor, &pyx, &PathBuf::from("csrc"), &PathBuf::from("build.rs")] {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    // The kernels are inline C in `_h2.pyx`. Taking them from there, not from a copy,
    // compares the port with the code that openTSNE runs.
    let source = fs::read_to_string(&pyx).unwrap();
    let block = source
        .split_once("cdef extern from *:")
        .and_then(|(_, rest)| rest.split("\"\"\"").nth(1))
        .expect("_h2.pyx has a block of inline C");
    assert!(block.contains("static double h2_kernel_rows_with_dof("), "the block holds the kernels");
    assert!(!block.contains('\\'), "Cython would interpret the block's escapes");
    fs::write(out.join("h2_kernels.h"), block).unwrap();

    let mut build = cc::Build::new();
    for dir in [vendor.clone(), vendor.join("tsne")] {
        let mut files: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "c"))
            .collect();
        files.sort();
        build.files(files);
    }
    // The flags of setup.py
    build
        .file("csrc/reference.c")
        .include(&vendor)
        .include(&out)
        .std("gnu11")
        .opt_level(3)
        .flag("-fno-fast-math")
        .flag("-ffp-contract=off")
        .warnings(false);
    let arm = env::var("CARGO_CFG_TARGET_ARCH").unwrap() == "aarch64";
    build.flag(if arm { "-mcpu=native" } else { "-march=native" });

    let mut links = Vec::new();
    if env::var("CARGO_CFG_TARGET_OS").unwrap() == "macos" {
        let brew = Command::new("brew").args(["--prefix", "libomp"]).output().unwrap();
        let omp = String::from_utf8(brew.stdout).unwrap();
        let omp = omp.trim();
        build.flag("-Xpreprocessor").flag("-fopenmp").include(format!("{omp}/include"));
        links.push(format!("cargo:rustc-link-search=native={omp}/lib"));
        links.push("cargo:rustc-link-lib=dylib=omp".into());
        links.push("cargo:rustc-link-lib=framework=Accelerate".into());
    } else {
        build.flag("-fopenmp").include("/usr/include/openblas");
        links.push("cargo:rustc-link-lib=dylib=gomp".into());
        links.push("cargo:rustc-link-lib=dylib=openblas".into());
        links.push("cargo:rustc-link-lib=dylib=m".into());
    }
    build.compile("h2pack_reference");
    // After the archive that needs them
    for link in links {
        println!("{link}");
    }
}
