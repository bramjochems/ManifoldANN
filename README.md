# ManifoldANN.jl

Experimental Julia package for approximate nearest neighbours (ANN) on manifolds. The codebase favors modular indices, fast SIMD-friendly distance helpers, and graph materialization hooks for downstream manifold algorithms.

ManifoldANN provides approximate nearest-neighbour (ANN) indices, geometry-aware kNN graphs (edges weighted using local tangent-plane estimates, optionally pruned by Ollivier-Ricci curvature) and geodesic distance estimation on data sampled from a manifold. It was written for the KU Leuven MSc thesis "Geodesic distance estimation via geometry-aware kNN graphs" by Bram Jochems. It is research code: experimental, not registered in the General registry, and the API may change.

## Install

```julia
pkg> add https://github.com/bramjochems/ManifoldANN
```

The first install precompiles about 190 dependencies (the LP and optimal-transport solvers among them) and takes a few minutes.

## Quick start

Estimate a geodesic distance on a Swiss roll, weighting each kNN edge with the curvature-free symmetric estimator (`CurvatureFreeSymmetric`, (4·d_E − d_T)/3 with d_T the mean of the two tangent-projected lengths). Adapted from `docs/examples/geodesic/05-edge-geodesic-estimators.jl`.

```julia
using ManifoldANN, Random

rng = MersenneTwister(2024)
n = 400
t = 1.5π .+ 2.5π .* rand(rng, n)          # position along the roll
h = 15.0 .* rand(rng, n)                  # height
data = vcat((t .* cos.(t))', h', (t .* sin.(t))')   # 3 × n, one point per column

index  = build_index(BruteForceIndex, data)
method = PCAMethod(intrinsic_dim=2)       # local tangent planes by PCA

model = build_geodesic_model(method, index, data; k=10,
                             edge_weight=CurvatureFreeSymmetric())

geodesic_distance(model, data, 1, n)      # node-to-node geodesic estimate
diagnostics(model).n_negative_fallbacks   # edges that fell back to the chord
```

For the other estimators (`EuclideanChord`, `TangentProjectedSymmetricMean`) and a comparison with the exact geodesic, run `julia --project=. docs/examples/geodesic/05-edge-geodesic-estimators.jl`.

## Implemented indices

### Single-Level Indices
- `BruteForceIndex` – exact baseline with multithreaded scans
- `KDTreeIndex` – variance/cyclic split heuristics
- `LSHIndex` – multi-table random hyperplane + binned hashes
- `HNSWIndex` – configurable layer planner, neighbor policies, traversal policies
- `NNDescentIndex` – policy-driven NN-Descent graph builder with greedy graph search queries (see `docs/examples/indices/05-nndescent-index.jl`)

### Multi-Level Indices
- `MultiLevelIndex` – FAISS-like hierarchical indices with pluggable transforms, routing strategies, and merge policies
  - Supports IVF (Inverted File with Vector quantization) via `KMeansTransform`
  - Arbitrary nesting depth for multi-level hierarchies
  - Configurable routing strategies (`TopKRouting`, `ExhaustiveRouting`)
  - See `docs/examples/indices/06-ivf-index.jl` and `docs/transforms.md` for details

## Geometry and Geodesic Distances

- Local geometry is fitted with `PCAMethod` plus a neighborhood strategy via `LocalGeometryEstimator`. Strategies include `FixedNeighborhood`, shrinking `AdaptiveNeighborhood` (with `FitErrorCriterion` or `DistortionCriterion`), and growing `ExpandingNeighborhood` (with `DistortionCriterion` or `SubspaceAngleCriterion`), letting you tune the set of points used in each PCA tangent plane.
- Weighted graphs (`build_weighted_graph`) carry per-node tangent planes and edge weights computed with a configurable `AbstractEdgeWeight`: `TangentProjectedSourceOnly` (default for `build_weighted_graph`; fast, asymmetric), `EuclideanChord` (default for `build_geodesic_model`), `TangentProjectedSymmetricMean`, `TangentProjectedSymmetricMax`, or `CurvatureFreeSymmetric`. Tangent planes can be unique per node (`NoSharing`) or reused when nearby planes are similar (`ShareSimilarTangents`).
- `build_geodesic_model` wraps an ANN index, weighted graph, and geometry method to answer geodesic distance queries. It supports node-to-node, point-to-node, and point-to-point queries by combining local tangent distances with Dijkstra shortest paths on the weighted graph.
- See runnable examples under `docs/examples/geodesic/` (e.g., `02-strategy-comparison.jl`) for end-to-end usage and strategy comparisons.

## Developing

There's a Makefile to automate common tasks:

### Running Tests
```bash
make test
```

### Formatting Code
```bash
make format
```

### Benchmarking

First-time setup (creates venv, installs dependencies):
```bash
make benchmark-setup
```

Run benchmarks:
```bash
make benchmark ARGS="fashion-mnist"
make benchmark ARGS="nytimes -k 20"
make benchmark ARGS="--list-configs"
```

The benchmark target automatically uses the virtual environment if available.

See [`benchmarking/README.md`](benchmarking/README.md) for detailed benchmarking documentation.


## Directory Layout

- `src/` - Julia package source code
- `test/` - `unit/` and `regression/` (both run on `Pkg.test()`); entry point `test/runtests.jl`
- `docs/examples/` - Runnable documentation examples
- `docs/design/` - Architecture decision records (ADRs)
- `docs/*.md` - Module overviews (indices, graphs, geometry, geodesic, curvature, transforms, preprocessing)
- `benchmarking/` - Benchmarking suite for ANN library comparison
  - `configs/` - Per-dataset YAML configurations
  - `benchmarking/` - Python package (utils, wrappers, registry)
  - `julia/` - Separate Julia environment for Julia library benchmarks
- `scripts/` - Tooling: `thesis/` (figures/results), `perf/` (fair-compare benchmarks), `cloud/` (running the thesis benchmarks on Azure VMs, see `scripts/cloud/DESIGN.md`), `archive/` (superseded one-shots). See `scripts/README.md`.

## License

MIT, see [`LICENSE`](LICENSE).
