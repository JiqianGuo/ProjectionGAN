# Descriptor definitions retained from the supplied evaluation script

All lengths are in voxel/pixel coordinates. No physical length calibration is
implied by BINVOX `scale=1` or the unit-grid STL exports. The original CSV names
are retained for downstream compatibility.

## Volumetric / point-cloud descriptors

The filtered occupied voxel centers are centered and projected onto the
eigenvectors of their covariance-like matrix. The three bounding extents in
that PCA frame are sorted as `L >= M >= S`. They are not an optimized
minimum-volume oriented bounding box or a direct 3D Feret measurement.

| CSV column | Definition |
| --- | --- |
| `elongation` | `M / L` |
| `aspect_ratio` | `S / L` |
| `flatness` | `S / M` |
| `sphericity` | `(36 * pi * V**2)**(1/3) / A` |
| `convexity` | `V / V_hull` |

`A` and `V` are surface area and absolute volume of the marching-cubes mesh
after Humphrey smoothing. `V_hull` is the absolute convex-hull volume of that
mesh. If fewer than ten occupied voxels remain or mesh extraction fails, the
function returns NaNs, retaining the original behavior. The descriptor name
`convexity` is retained even though this volume ratio is sometimes called solidity.

## Descriptors from randomly rotated silhouettes

The original procedure draws two independent angles in `[0, pi)`, builds
`T_z @ T_y`, rotates the voxel centers about `(32, 32, 32)`, rounds with the
original integer conversion, clips points to the domain, swaps the second and
third coordinates, and projects along the last axis. This two-angle sampling
is retained as supplied and is not claimed to be a uniform SO(3) sampler.

For every nonempty projection with a usable contour, the largest external
contour is used for area/perimeter measurements. Feret measurements retain
the original full binary silhouette input to `feret.all`.

Let `mean_area`, `mean_perimeter`, and `mean_hull_perimeter` be the means over
valid projections. Let `F_L` be the maximum of the per-projection maximum
Feret lengths, `F_W` the maximum of the per-projection minimum Feret widths,
and `F_T` the minimum of the per-projection minimum Feret widths.

| CSV column | Definition |
| --- | --- |
| `sphericity_3d` | `sqrt(4 * pi * mean_area / mean_perimeter**2)` |
| `roundness_3d` | `4 * mean_area / (pi * F_L**2)` |
| `convexity_3d` | `mean_hull_perimeter / mean_perimeter` |
| `wl_aspect_ratio_3d` | `F_W / F_L` |
| `tl_ratio` | `F_T / F_L` |
| `tw_ratio` | `F_T / F_W` |

Despite their historical suffixes, these six columns are derived from **2D
silhouettes** and are distinct from volumetric mesh descriptors. The formulas
operate on mean areas/perimeters before forming ratios; they are not the
mean of separately computed per-image ratios.

Invalid values remain NaN. Summary statistics exclude nonfinite values,
report their finite sample count, and use population standard deviation
(`numpy.std` with `ddof=0`). Empty particles are retained in the archives and
per-particle CSV rather than resampled, matching the original scientific path.
