#!/usr/bin/env bash
# An independent prefix; no global installation or ExaFMM dependency.
set -euo pipefail
if (($# != 2)); then
    echo 'Usage: install-tetraleaf-backend.sh PREFIX PYTHON' >&2
    exit 2
fi
prefix=$(realpath -m "$1")
python_executable=$(realpath "$2")
revision=ded9f719946f88a975f7ddb37919641acf3b0434
mkdir -p "$prefix"
if [[ ! -d "$prefix/source/.git" ]]; then
    git clone https://github.com/ignacia-fp/bempp-cl.git "$prefix/source"
    git -C "$prefix/source" checkout --detach "$revision"
fi
[[ $(git -C "$prefix/source" rev-parse HEAD) == "$revision" ]]
[[ -z $(git -C "$prefix/source" status --porcelain --untracked-files=no) ]]
export CARGO_HOME="$prefix/cargo-home"
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
bash "$prefix/source/native/tetraleaf/build.sh" --locked
mkdir -p "$prefix/lib"
cp "$prefix/source/native/tetraleaf/target/release/libbempp_tetraleaf.so" "$prefix/lib/"
"$python_executable" -m pip install "$prefix/source" 'mpi4py>=3.1,<5'
printf 'export BEMPP_TETRALEAF_LIBRARY=%q\n' "$prefix/lib/libbempp_tetraleaf.so" >"$prefix/activate.sh"
git -C "$prefix/source" rev-parse HEAD >"$prefix/source-revision.txt"
sha256sum "$prefix/lib/libbempp_tetraleaf.so" >"$prefix/library.sha256"
echo "Use the selected Python environment and source $prefix/activate.sh"
