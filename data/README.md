# Limestone training silhouettes

`limestone_2000.npy` is the unmodified user-supplied training array:

| Property | Value |
| --- | --- |
| Shape | `(2000, 64, 64)` |
| dtype | `float64` |
| Pixel values | `-1` and `1` |
| Size | 65,536,128 bytes |
| SHA-256 | `26bae01cde726999d218307cd00bab339d6e5abd40cd39a3ffa5e9788a918164` |

The data contains 2D silhouettes, not 3D voxel training targets. The manuscript
describes limestone source particles from the PARROT database. Before release,
the authors should add the exact source dataset identifier, original citation,
image-preparation provenance, and redistribution license. Those details cannot
be recovered from this NumPy array alone.

The provided preparation archive includes the array so it can be used directly.
For GitHub, place this file at this path. If Git LFS is preferred, run
`git lfs track 'data/*.npy'` before adding the data, and commit the resulting
`.gitattributes`. Alternatively, distribute the same bytes as a release asset
and document its real download URL here once the repository exists.

The wheel intentionally excludes training data; use a checkout/archive for this example.
