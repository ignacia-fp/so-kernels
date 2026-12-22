# Reconstructible experiment operators

The raw runner accepts a `python_operator` specification for a trusted
experiment-specific composite operator:

```json
{
  "operator_type": "python_operator",
  "parameters": {
    "module": "inlet_rsrs_operator",
    "source_sha256": "<SHA256 of the adapter module>",
    "factory": "create_operator",
    "parameters": {"manifest": "/absolute/path/manifest.json"}
  }
}
```

Make the module importable in the parent and spawned sampling processes.
The factory returns an operator with `shape`, `dtype`, `points`, `matmat`
and an explicit algebraic `transpose_matmat` (or `transpose_operator`).
For complex operators, SciPy's `rmatmat` is an adjoint and must be conjugated
on both sides to implement that transpose. Double precision remains the
choice of the adapter. Retain native batched actions inside `matmat`.

The adapter checksum is verified whenever it is reconstructed and is part
of the immutable raw-cache identity. If the module loads other source files
or uses a mesh/native library, include their version/checksum identities in
its parameters and validate them too. A changed operator requires a new
cache. Existing built-in operator names and defaults are unchanged.
