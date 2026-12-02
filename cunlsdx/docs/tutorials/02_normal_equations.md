# 2. Normal equations for many small problems

**You will learn:** how to accumulate H = Σ JᵀJ and g = Σ Jᵀr for thousands of small,
independent problems, a warp per residual block, into dense matrices that a batched solver
(cuSolverDx, Warp `tile_cholesky`) takes.
**Modules:** [`normal`](../reference/normal.md).

## The layout

Each graph has 8 SE(2) poses, and pose 0 is fixed (it anchors the graph). The unknowns of a
graph are the tangents of poses 1–7: 21 rows. Pose p starts at row 3(p − 1):

```cpp
constexpr int kPoses = 8, kEdges = 8, kN = 3 * (kPoses - 1);
__host__ __device__ int StateOffset(int pose) { return pose == 0 ? -1 : 3 * (pose - 1); }
```

A negative offset marks a fixed state: its rows and columns are skipped. That's all it takes to
fix a state.

## The storage

`DenseStorage` describes where one item's entries go: one graph's row-major kN x kN H and its g.

```cpp
const int state_offsets[2] = {StateOffset(edge_left[edge]), StateOffset(edge_right[edge])};
const normal::DenseStorage storage{state_offsets, hessians + graph * kN * kN, kN,
                                   gradients + graph * kN};
```

To keep one triangle only (half the atomics), set `storage.view = normal::View::kLower`. If your
solver reads H column-major, use the opposite triangle: H is symmetric, so a column-major lower
triangle is a row-major `kUpper`.

## The kernel

A warp per edge. Each warp needs a small shared-memory stage:

```cpp
constexpr int kWarpsPerBlock = 4;

__global__ void AssembleKernel(int num_graphs, const int *edge_left, const int *edge_right,
                               const float *residuals, const float *jacobians, float *hessians,
                               float *gradients) {
  __shared__ float stage[kWarpsPerBlock][normal::WarpStageFloats(3, 6)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int edge = blockIdx.x * kWarpsPerBlock + warp;
  if (edge >= num_graphs * kEdges) return;  // the whole warp leaves together
  const int graph = edge / kEdges;
  const int state_offsets[2] = {StateOffset(edge_left[edge]), StateOffset(edge_right[edge])};
  const int state_tangent_sizes[2] = {3, 3};
  const normal::DenseStorage storage{state_offsets, hessians + graph * kN * kN, kN,
                                     gradients + graph * kN};
  normal::AccumulateItemWarp(jacobians + 18 * edge, residuals + 3 * edge, /*num_residuals=*/3,
                             /*num_states=*/2, state_tangent_sizes, stage[warp], lane, storage);
}
// launch: <<<ceil(num_graphs * kEdges / kWarpsPerBlock), 32 * kWarpsPerBlock>>>
```

Rules:

- **Zero first**: zero `hessians` and `gradients` before the launch, because accumulation adds.
- **Whole warps**: all 32 lanes must call `AccumulateItemWarp` with the same item, so return
  per warp, never per lane.
- **Stage size**: the stage holds `WarpStageFloats(num_residuals, J)` floats.
  `normal::kMaxWarpStageFloats` fits every built-in factor.
- **Tiny Jacobians**: for very small items, or if you already run a thread per item, use
  `AccumulateItem<true>` instead, with no stage. The warp version is 4–28x faster for
  12-column items.

## Check

Compare one graph's H and g with a host computation of Σ JᵀJ and Σ Jᵀr. Note that the rows of
pose 0 do not exist.

**Next:** [3. A complete Levenberg-Marquardt solve](03_lm_solve.md).
