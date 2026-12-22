"""Discovery and diagnostics for the native Bempp-rs and KiFMM wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType


@dataclass(frozen=True)
class BackendModules:
    """The native Python modules used by :mod:`so_kernels`."""

    bempp: ModuleType
    kifmm: ModuleType
    operators: ModuleType
    bempp_cl: ModuleType


def load_bempp() -> ModuleType:
    """Load the Python wrapper installed by the Bempp-rs repository."""

    try:
        return import_module("bempp")
    except ImportError as exc:  # pragma: no cover - installation dependent
        raise ImportError(
            "Bempp-rs is not installed in this Python environment. Run "
            "so-kernels/scripts/install-backends.sh with this interpreter."
        ) from exc


def load_kifmm() -> ModuleType:
    """Load the existing KiFMM-rs Python wrapper."""

    try:
        return import_module("kifmm_py")
    except ImportError as exc:  # pragma: no cover - installation dependent
        raise ImportError(
            "kifmm_py is not installed in this Python environment. Run "
            "so-kernels/scripts/install-backends.sh with this interpreter."
        ) from exc


def load_optimized_kifmm() -> ModuleType:
    """Load the KiFMM C API adapter used by the optimized Bempp-cl backend."""

    try:
        return import_module("bempp_cl.api.fmm.kifmm")
    except ImportError as exc:  # pragma: no cover - installation dependent
        raise ImportError(
            "The optimized Bempp-cl KiFMM adapter is unavailable. Install the "
            "Bempp-cl fork and set BEMPP_KIFMM_LIBRARY to its KiFMM build."
        ) from exc


def load_operators() -> ModuleType:
    """Load the high-level Bempp-rs operator extension."""

    try:
        return import_module("bempp_rs_operators")
    except ImportError as exc:  # pragma: no cover - installation dependent
        raise ImportError(
            "bempp_rs_operators is not installed in this Python environment. Run "
            "so-kernels/scripts/install-backends.sh with this interpreter."
        ) from exc


def load_bempp_cl() -> ModuleType:
    """Load the Bempp-cl fork used by rsrs-exps."""

    try:
        module = import_module("bempp_cl")
        # Bempp-cl does not guarantee that importing its namespace eagerly
        # attaches the public ``api`` package.
        if not hasattr(module, "api"):
            module.api = import_module("bempp_cl.api")
        return module
    except ImportError as exc:  # pragma: no cover - installation dependent
        raise ImportError(
            "bempp_cl is not installed in this Python environment. Run "
            "so-kernels/scripts/install-backends.sh with this interpreter."
        ) from exc


def load_backends() -> BackendModules:
    """Load and return both native backend modules."""

    return BackendModules(
        bempp=load_bempp(),
        kifmm=load_kifmm(),
        operators=load_operators(),
        bempp_cl=load_bempp_cl(),
    )


def backend_status() -> dict[str, str | None]:
    """Return import/version information without raising on missing backends."""

    status: dict[str, str | None] = {}
    for distribution, module_name in (
        ("bempp-rs", "bempp"),
        ("kifmm_py", "kifmm_py"),
        ("bempp-rs-operators", "bempp_rs_operators"),
        ("bempp-cl", "bempp_cl"),
    ):
        try:
            module = import_module(module_name)
        except ImportError:
            status[distribution] = None
        else:
            status[distribution] = str(getattr(module, "__version__", "installed"))
    return status


def optimized_backend_provenance(fmm_backend: str = "kifmm") -> dict:
    """Identify the actual imported Bempp package and loaded native library."""
    import hashlib
    import os
    from pathlib import Path

    bempp = load_bempp_cl()
    if fmm_backend == 'tetraleaf':
        adapter = import_module('bempp_cl.api.fmm.tetraleaf')
        library = adapter._load_library()
        native_path = Path(library._name).resolve()
        requested = os.environ.get('BEMPP_TETRALEAF_LIBRARY')
        if requested and native_path != Path(requested).expanduser().resolve():
            raise RuntimeError('loaded Tetraleaf differs from requested library; use a fresh process')
        required = ('bempp_tetraleaf_create', 'bempp_tetraleaf_apply',
                    'bempp_tetraleaf_dipoles', 'bempp_tetraleaf_destroy')
        if any(not hasattr(library, symbol) for symbol in required):
            raise RuntimeError('Tetraleaf library lacks required bridge ABI symbols')
        return dict(native_backend=fmm_backend, bempp_module=str(Path(bempp.__file__).resolve()),
            tetraleaf_adapter=str(Path(adapter.__file__).resolve()), tetraleaf_library=str(native_path),
            tetraleaf_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
            required_abi_symbols=list(required),
            thread_environment={k:os.environ.get(k) for k in ('RAYON_NUM_THREADS',
                'NUMBA_NUM_THREADS', 'NUMBA_THREADING_LAYER', 'OPENBLAS_NUM_THREADS',
                'OMP_NUM_THREADS', 'BEMPP_TETRALEAF_BATCH')})
    if fmm_backend != 'kifmm':
        raise ValueError('expected kifmm or tetraleaf')
    adapter = load_optimized_kifmm()
    library = adapter._load_kifmm_library()
    native_path = Path(library._name).resolve()
    requested = os.environ.get("BEMPP_KIFMM_LIBRARY")
    if requested and native_path != Path(requested).expanduser().resolve():
        raise RuntimeError(f"loaded KiFMM {native_path} differs from requested {requested}; use a fresh process")
    required = ("kifmm_fft_apply_into", "kifmm_fft_batch_into", "kifmm_fft_apply_f32_into",
                "kifmm_modified_helmholtz_fft_apply_into", "kifmm_helmholtz_combined_into")
    missing = [name for name in required if not hasattr(library, name)]
    if missing:
        raise RuntimeError(f"KiFMM library lacks required optimized ABI symbols: {missing}")
    result = {
        "native_backend": fmm_backend,
        "bempp_module": str(Path(bempp.__file__).resolve()),
        "kifmm_adapter": str(Path(adapter.__file__).resolve()),
        "kifmm_library": str(native_path),
        "kifmm_sha256": hashlib.sha256(native_path.read_bytes()).hexdigest(),
        "required_abi_symbols": list(required),
        "cached_near_field_supported": hasattr(import_module("bempp_cl.api.fmm.helpers"),
                                                 "get_cached_local_interaction_evaluator"),
        "thread_environment": {key: os.environ.get(key) for key in (
            "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER",
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
            "OMP_PROC_BIND", "OPENBLAS_MAIN_FREE", "GOTOBLAS_MAIN_FREE", "BEMPP_KIFMM_BATCH",
            "KIFMM_DENSE_BACKEND", "KIFMM_SVD_BACKEND", "KIFMM_SVD_THREADS", "KIFMM_P2P_BACKEND")},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }
    return result
