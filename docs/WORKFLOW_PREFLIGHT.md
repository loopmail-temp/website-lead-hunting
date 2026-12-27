# Workflow preflight

The preflight engine is a read-only, manifest-driven readiness gate for the
Yahoo website-assessment test repository. It checks repository/branch identity,
required paths, JSON validity, Python compilation, and a focused regression
suite. It writes a machine-readable JSON report and exits non-zero when any
check fails.

## Run locally

```bash
python -m pip install pytest pillow
python tools/workflow_preflight.py \
  --manifest config/workflow-preflight.json \
  --profile website_assessment \
  --report workflow-preflight-report.json
```

The command does not dispatch workflows, modify source files, change branches,
or mutate assessment data. A local run without GitHub environment variables
still validates filesystem and code prerequisites; repository and branch
identity are enforced when the corresponding GitHub Actions variables exist.

## Extend safely

Add checks to a named profile in `config/workflow-preflight.json`. Supported
keys are `repository`, `ref`, `required_paths`, `json_files`,
`python_compile`, and `test_files`. Paths are resolved beneath the supplied
repository root; parent traversal is rejected. Unknown profiles fail closed.

Keep profiles workflow-specific. Do not make one workflow depend on unrelated
credentials, private data, or another workflow's runtime. Secret values are
never read or printed by this checker. If a future check needs to establish
credential availability, it should test only the minimum permitted capability
without exposing the secret.

## Decision semantics

- `ready`: every configured check passed.
- `blocked`: at least one prerequisite, configuration, compile, or test check
  failed.

A ready result means the declared preflight checks passed. It is not proof that
an external provider, live website, GitHub Actions finalizer, or production
workflow will succeed. Real execution and authoritative downstream
verification remain separate stages.
