#!/usr/bin/env bash
# Build the optimized native KiFMM shared library for the Bempp-cl adapter.
set -euo pipefail
root=$(cd "${1:?Usage: build-kifmm.sh KIFMM_CHECKOUT}" && pwd)
cd "$root"
if [[ ! -f Cargo.lock || ! -f kifmm/Cargo.toml ]]; then
    echo "Use the optimized KiFMM checkout with its pinned Cargo.lock." >&2
    exit 1
fi
if [[ ! -f fftw-src/fftw-3.3.9/configure ]]; then
    archive=fftw-src/fftw-3.3.9.tar.gz
    if [[ ! -f "$archive" ]]; then
        curl -fsSL https://www.fftw.org/fftw-3.3.9.tar.gz -o "$archive"
    fi
    checksum=bf2c7ce40b04ae811af714deb512510cc2c17b9ab9d6ddcf49fe4487eea7af3d
    if command -v sha256sum >/dev/null; then
        printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c -
    else
        printf '%s  %s\n' "$checksum" "$archive" | shasum -a 256 -c -
    fi
    tar xf "$archive" -C fftw-src
fi
export RUSTFLAGS="${KIFMM_RUSTFLAGS:--C target-cpu=native}"
export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:--isystem $(cc -print-file-name=include)}"
features=${KIFMM_FEATURES:-rlst/openblas,rlst/disable_system_blas_lapack,rlst/sleef}
# Keep the runtime location predictable even with a global Cargo target-dir.
export CARGO_TARGET_DIR="$root/target"
cargo build --locked --release -p kifmm --features "$features"
