# Saved experiment results

| Folder | Contents |
|---|---|
| `masks/` | Mask experiments, recorded terrain, and contribution analysis |
| `predictive/` | Local imitation-learning and own-journey training runs |
| `teacher/` | Direct predictive-teacher route comparisons and pictures |
| `output/` | Earlier output-layer random searches and steering experiments |
| `hidden/` | Earlier hidden-layer searches |
| `kaggle/` | Imported Kaggle outputs, grouped by original run name |

Keep a complete run folder together: candidates, examples, settings, scores, and
plots belong to the same experiment. Generated bulk results remain ignored by Git
where they were ignored before the reorganization. Historical report contents
retain their original recorded paths and settings; see `docs/guides/file_moves.tsv`
when locating a moved run.

The latest best network is in
`masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy`.
The project's main README explains which candidates and recordings to use.
