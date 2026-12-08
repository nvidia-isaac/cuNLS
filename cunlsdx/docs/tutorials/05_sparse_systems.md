# 5. Large sparse systems: CSR and BSR

**You will learn:** how to accumulate the normal equations of one large problem straight into a
sparse matrix: CSR for cuDSS, or BSR for Warp's `BsrMatrix` and cuSPARSE.
**Modules:** [`normal`](../reference/normal.md).

## The problem

A large SE(3) pose graph: one problem with many 6-dof poses (state slot b of an edge starts at
row `edge_state_offsets[2 * edge + b]`, or −1 when fixed). H is sparse: block (a, b) is nonzero
only where an edge connects poses a and b.

## Step 1: the pattern (host, once)

The pattern lists which entries of H exist. Build it however you like (for example
`warp.sparse.bsr_from_triplets`, or a sort of the edges' blocks), but it must satisfy:

- **Sorted rows**: column indices sorted within each row.
- **State granularity**: every row of a state holds the same columns. A pattern built from the
  states' blocks does.
- **Triangle**: for a `View::kLower` storage, the pattern holds only the lower triangle (column
  ≤ row). That's the triangle cuDSS's lower view reads.

## Step 2: write offsets (device, once per pattern)

Finding where each block of each edge goes takes a binary search. Do it once per pattern, not
every iteration:

```cpp
__global__ void WriteOffsetsKernel(int num_edges, const int *edge_state_offsets,
                                   const int *row_offsets, const int *column_indices,
                                   int *write_offsets) {  // 2 x 2 per edge
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= num_edges) {
    return;
  }
  normal::FindWriteOffsets(/*num_states=*/2, edge_state_offsets + 2 * edge, /*tile_size=*/1,
                           row_offsets, column_indices, write_offsets + 4 * edge);
}
```

An entry of −1 means the block is not stored: a fixed state, or the triangle the view leaves
out.

## Step 3: accumulate (every iteration)

The kernel matches tutorial 2; only the storage differs:

```cpp
__global__ void AssembleCsrKernel(int num_edges, const int *edge_state_offsets,
                                  const int *row_offsets, const int *write_offsets,
                                  const float *residuals, const float *jacobians, float *values,
                                  float *gradient) {
  __shared__ float stage[4][normal::WarpStageFloats(6, 12)];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int edge = blockIdx.x * 4 + warp;
  if (edge >= num_edges) {
    return;
  }
  const int state_tangent_sizes[2] = {6, 6};
  const auto storage =
      normal::CsrStorage(edge_state_offsets + 2 * edge, 2, row_offsets, write_offsets + 4 * edge,
                         values, gradient, normal::View::kLower);
  normal::AddToNormalEquationsWarp(jacobians + 72 * edge, residuals + 6 * edge, 6, 2,
                             state_tangent_sizes, stage[warp], lane, storage);
}
```

Zero `values` and `gradient` first. Then hand (`row_offsets`, `column_indices`, `values`) to
cuDSS as a CSR matrix with the lower view (`cudssMatrixCreateCsr`). The offsets may be `int` or
`long long`: `CsrStorage` is a template over the offset type.

## BSR instead of CSR

With tiles of s x s (row-major within a tile), each atomic touches a whole tile's cache line.
In the benchmarks, that's about 2x the bandwidth of CSR. The tile size must divide every free
state's tangent size: s = 3 works for poses of 6 and points of 3.

```cpp
const normal::BsrStorage<int> storage{edge_state_offsets + 2 * edge, /*num_states=*/2,
                                      /*tile_size=*/3, tile_row_offsets,
                                      write_offsets + 4 * edge, tile_values, gradient,
                                      normal::View::kFull};
```

Fill the write offsets with `FindWriteOffsets(..., /*tile_size=*/3, tile_row_offsets,
tile_column_indices, ...)` over the tile pattern.

## The rest

For a single large problem, step control is one `step::State` (a thread in a one-thread
kernel). The step measurements need sparse reductions: δᵀHδ from your sparse matrix-vector
product, δᵀDδ from the diagonal. Everything else follows [tutorial 3](03_lm_solve.md).

## Check

On a small graph, convert the CSR matrix to dense and compare it with `DenseStorage` results
for the same factors: the lower triangles must match exactly.

**Next:** [6. Constraints with the augmented Lagrangian](06_constraints.md).
