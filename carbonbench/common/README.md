# carbonbench-common

Shared Python utilities for CarbonBench projects.

This package is managed as part of the repository's uv workspace. From the
repository root, install all workspace dependencies with:

```console
uv sync
```

Import the package as `carbonbench_common`. Compute-backend helpers require the
`compute` extra and are available from `carbonbench_common.compute`.
