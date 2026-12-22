"""Serializable operator specifications and the public operator factory."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .bempp_cl import (
    bempp_cl_helmholtz_combined,
    bempp_cl_helmholtz_combined_optimized,
    bempp_cl_laplace_single_layer,
)
from .biegrid import BIEGridOperator
from .helmholtz import HelmholtzParticleFmm
from .laplace import LaplaceParticleFmm
from .native import BemppRsLaplaceSingleLayer


@dataclass(frozen=True)
class OperatorSpec:
    """Pickle- and JSON-friendly description of an operator construction."""

    operator_type: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"operator_type": self.operator_type, "parameters": dict(self.parameters)}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "OperatorSpec":
        return cls(str(values["operator_type"]), dict(values.get("parameters", {})))


def _biegrid(variant: str) -> Callable[..., BIEGridOperator]:
    def construct(**parameters: Any) -> BIEGridOperator:
        return BIEGridOperator(variant=variant, **parameters)

    return construct


def _particle_fmm(operator_type: Callable[..., Any]) -> Callable[..., Any]:
    """Build a particle FMM from arrays or a suite-friendly ``points_path``."""

    def construct(**parameters: Any) -> Any:
        values = dict(parameters)
        points_path = values.pop("points_path", None)
        sphere_points = values.pop('sphere_points', None)
        if sphere_points is not None:
            if points_path is not None or 'sources' in values or 'targets' in values:
                raise ValueError('sphere_points cannot accompany explicit point clouds')
            count = int(sphere_points)
            if count != sphere_points or count < 4:
                raise ValueError('sphere_points must be an integer of at least four')
            index = np.arange(count)+.5
            z = 1-2*index/count
            phi = index*np.pi*(3-np.sqrt(5))
            radius = np.sqrt(1-z*z)
            sources = targets = np.column_stack((radius*np.cos(phi), radius*np.sin(phi), z))
        elif points_path is not None:
            points = np.load(points_path, mmap_mode="r")
            sources = values.pop("sources", points)
            targets = values.pop("targets", points)
        else:
            try:
                sources = values.pop("sources")
                targets = values.pop("targets")
            except KeyError as exc:
                raise TypeError(
                    "particle FMM requires sources/targets or points_path"
                ) from exc
        return operator_type(sources, targets, **values)

    return construct


def _python_operator(module: str, source_sha256: str, *, factory: str = 'create_operator',
                     parameters: Mapping[str, Any] | None = None) -> Any:
    """Load a trusted experiment adapter with an immutable source identity.

    This lets spawned sampling workers reconstruct composed scientific
    operators without adding their implementation to the sampling suite.
    """
    if not factory.isidentifier() or factory.startswith('_'):
        raise ValueError('factory must name a public module-level function')
    adapter = import_module(module)
    source = Path(adapter.__file__)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha256:
        raise ValueError('Python operator adapter source checksum mismatch')
    constructor = getattr(adapter, factory)
    return constructor(**dict(parameters or {}))


_OPERATORS: dict[str, Callable[..., Any]] = {
    'python_operator': _python_operator,
    "biegrid_real_symmetric": _biegrid("real_symmetric"),
    "biegrid_real_nonsymmetric": _biegrid("real_nonsymmetric"),
    "biegrid_complex_symmetric": _biegrid("complex_symmetric"),
    "biegrid_complex_nonsymmetric": _biegrid("complex_nonsymmetric"),
    "bempp_rs_laplace_single_layer": BemppRsLaplaceSingleLayer,
    "bempp_cl_laplace_single_layer": bempp_cl_laplace_single_layer,
    "bempp_cl_helmholtz_combined": bempp_cl_helmholtz_combined,
    "bempp_cl_helmholtz_combined_optimized": bempp_cl_helmholtz_combined_optimized,
    "laplace_particle_fmm": _particle_fmm(LaplaceParticleFmm),
    "helmholtz_particle_fmm": _particle_fmm(HelmholtzParticleFmm),
    "regularized_laplace_kifmm": _particle_fmm(LaplaceParticleFmm),
    "regularized_helmholtz_kifmm": _particle_fmm(HelmholtzParticleFmm),
    "regularized_laplace_fmm": _particle_fmm(LaplaceParticleFmm),
    "regularized_helmholtz_fmm": _particle_fmm(HelmholtzParticleFmm),
}


def available_operators() -> tuple[str, ...]:
    return tuple(sorted(_OPERATORS))


def create_operator(spec: OperatorSpec | Mapping[str, Any] | str, **parameters: Any) -> Any:
    """Construct one process-local operator from a named specification."""

    if isinstance(spec, str):
        spec = OperatorSpec(spec, parameters)
    elif not isinstance(spec, OperatorSpec):
        spec = OperatorSpec.from_dict(spec)
    elif parameters:
        raise TypeError("parameters must be stored in OperatorSpec when a spec is supplied")
    try:
        constructor = _OPERATORS[spec.operator_type]
    except KeyError as exc:
        choices = ", ".join(available_operators())
        raise ValueError(f"unknown operator type {spec.operator_type!r}; choose from {choices}") from exc
    return constructor(**dict(spec.parameters))
