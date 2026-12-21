#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/install-backends.sh [options]

Install the low-level Bempp-rs wrapper, the persistent high-level Bempp-rs
operator extension, native KiFMM shared library, and so-kernels façade inside one
explicitly selected Python environment.

Options:
  --python PATH       Python interpreter to target (default: python3)
  --workspace PATH    Parent containing bempp-rs, kifmm, and
                      so-kernels (default: parent of this repository)
  --bempp-cl PATH     Bempp-cl checkout to install (default:
                      WORKSPACE/bempp-cl)
  --legacy-kifmm      Also install the legacy Python 3.10 KiFMM wrapper
  --editable          Install Python repositories in editable mode
  --no-build-isolation
                      Pass --no-build-isolation to native package installs
  -h, --help          Show this help
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname "$script_dir")"
workspace_dir="$(dirname "$repo_dir")"
python_executable="python3"
editable=false
no_build_isolation=false
bempp_cl_repo=""
legacy_kifmm=false

while (($#)); do
    case "$1" in
        --python)
            python_executable="$2"
            shift 2
            ;;
        --workspace)
            workspace_dir="$2"
            shift 2
            ;;
        --legacy-kifmm)
            legacy_kifmm=true
            shift
            ;;
        --editable)
            editable=true
            shift
            ;;
        --bempp-cl)
            bempp_cl_repo="$2"
            shift 2
            ;;
        --no-build-isolation)
            no_build_isolation=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

bempp_repo="$workspace_dir/bempp-rs"
kifmm_repo="$workspace_dir/kifmm/kifmm"
if [[ ! -d "$kifmm_repo" ]]; then
    kifmm_repo="$workspace_dir/kifmm-for-rsrs/kifmm"
fi
operators_repo="$bempp_repo/python-operators"
facade_repo="$workspace_dir/so-kernels"
if [[ -z "$bempp_cl_repo" ]]; then
    bempp_cl_repo="$workspace_dir/bempp-cl"
    if [[ ! -d "$bempp_cl_repo" ]]; then
        bempp_cl_repo="$workspace_dir/bempp-cl-wp2"
    fi
fi

for path in "$bempp_repo" "$operators_repo" "$kifmm_repo" "$bempp_cl_repo" "$facade_repo"; do
    if [[ ! -d "$path" ]]; then
        echo "Required repository directory not found: $path" >&2
        exit 1
    fi
done

if $legacy_kifmm; then
    "$python_executable" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Legacy KiFMM wrapper requires Python 3.10"'
fi

pip_args=(--upgrade)
if $editable; then
    pip_args+=(--editable)
fi
native_args=()
if $no_build_isolation; then
    native_args+=(--no-build-isolation)
fi

"$python_executable" -m pip install "${pip_args[@]}" "${native_args[@]}" "$bempp_repo"
"$python_executable" -m pip install "${pip_args[@]}" "${native_args[@]}" "$operators_repo"
bash "$script_dir/build-kifmm.sh" "$(dirname "$kifmm_repo")"
if $legacy_kifmm; then
    "$python_executable" -m pip install "${pip_args[@]}" "${native_args[@]}" "$kifmm_repo"
fi
if [[ $(uname -s) == Darwin ]]; then
    libname=libkifmm.dylib
else
    libname=libkifmm.so
fi
export BEMPP_KIFMM_LIBRARY="$(cd "$(dirname "$kifmm_repo")" && pwd)/target/release/$libname"
echo "For subsequent runs: export BEMPP_KIFMM_LIBRARY=\"$BEMPP_KIFMM_LIBRARY\""
"$python_executable" -m pip install "${pip_args[@]}" "$bempp_cl_repo"
"$python_executable" -m pip install "${pip_args[@]}" "$facade_repo[dev]"

"$python_executable" - <<'PY'
import bempp
import bempp_rs_operators
import bempp_cl
import so_kernels

print("Backend imports succeeded:")
print(f"  bempp:        {bempp.__file__}")
print(f"  operators:    {bempp_rs_operators.__file__}")
print(f"  bempp_cl:     {bempp_cl.__file__}")
from bempp_cl.api.fmm.kifmm import _load_kifmm_library
print(f"  KiFMM:        {_load_kifmm_library()._name}")
print(f"  so_kernels:{so_kernels.__file__}")
print(f"  status:       {so_kernels.backend_status()}")
PY
