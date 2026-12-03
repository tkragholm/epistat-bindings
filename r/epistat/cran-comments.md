## Test environments

* macOS 27.2 (arm64), R 4.6.2, rustc 1.100.1, local
* Ubuntu, macOS and Windows (x86_64), R release, GitHub Actions

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new submission.

## Rust

The package is implemented in Rust and follows the CRAN guidance on using
Rust. All crates, including the package's own core crate and the 'epistat'
crates, are bundled as source in `src/rust/vendor.tar.xz`, and cargo builds
from them offline, with two jobs and with `CARGO_HOME` inside the build
directory. The rustc and cargo versions are printed before compilation, and
the build tree is removed after linking. Test files, benchmarks, examples and
prebuilt binaries of the bundled crates are removed from the bundle, and so
are the modules of `windows-sys` that no enabled feature reads. The authors
and licences of the bundled crates are listed in `inst/AUTHORS`.

`SystemRequirements` states rustc >= 1.100, the minimum version the package
declares. On Windows the build needs the `x86_64-pc-windows-gnu` target of
Rust, and stops with a message naming it when it is missing.

The source package is larger than 5 MB because of the bundled crates.
