# Terrain prototypes

`prototypes.npy` contains four arrays of 121 values (one 11 x 11 mask per row).
They are terrain-derived blend targets used by Differential Evolution. They
are candidate-generation inputs, not the selected final rover. The final
masks are the first 484 values in `../artifacts/best_candidate.npy`.

The prototype SHA256 and original provenance are retained in the selected
result's evaluation identity and local research archive.
