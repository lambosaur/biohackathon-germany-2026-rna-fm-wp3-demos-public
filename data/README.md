# data

Input data of the demos: sequences, labels, splits, sequence features and base pairs.
`config.toml` at the root of the repository sets the path of each folder.

| Folder          | Content                                                                                     | In git |
| --------------- | ------------------------------------------------------------------------------------------- | ------ |
| `subsets/`      | `index.tsv` (one row per collection, dataset and split) and the row lists `<split>.ids.txt` | no     |
| `inputs/`       | sequences and labels, `<collection>/<dataset>/<major>/<split>.tsv.gz`                       | no     |
| `covariates/`   | length, GC, uAUG and other sequence features, same layout as `inputs/`                      | no     |
| `goldstandard/` | base pairs of `pdb_ss` and `archiveii_nr` (`.npz`)                                          | no     |
| `wp1_qc/`       | WP1 class-QC results, `combined_classes_results.csv`                                        | yes    |

The first four folders come from the package `wp3-data.tar.gz`.
`README.md` at the root of the repository shows how to get the packages.

## wp1_qc

Source: Sammut S, Gresova K. Quality control results for genomic sequence benchmark datasets.
Zenodo, version 1.0.0, 2026-10-12. doi: 10.5281/zenodo.23324188.
File: `combined_classes_results.csv`,
sha256 `44bbd369e83370ce8f26c73f44357e12a023b2acc0f4be0d8e65eca0386293e0`.
Licence: CC-BY-4.0.
The file is not changed. genomic-benchmarks-data reads the same file (`genomic_benchmarks_data.qc`).
