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

The latest saved candidate by fitness is
`masks/mask_coverage_20261106_133215_245804Z/best_network_candidate.npy`:
3.087070 with 17/30 collections. The newer higher-collection alternative is
`predictive/four_step_steering_20261106_144038_138607Z/best_collection_candidate.npy`:
3.139301 with 19/30 collections after four-step teacher imitation.
The previous 3.350656 / 19-collection file remains in
`masks/mask2_lookahead_updates_20261105_171752_582126Z/best_network_candidate.npy`.
The project's main README explains the score/collection tradeoff and teacher reference.

The completed Kaggle blend study is in `kaggle/all_mask_blends_20261106_b3a0bb7d/`.
Its `best_teacher_candidate.npy` keeps the original teacher; `alternatives/`
preserves the 29-collection mask-3 option with its worse-fitness tradeoff.
`review.json` and `paired_scenarios.csv` contain the validated comparison.
