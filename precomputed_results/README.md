# precomputed_results

Results of the WP3 precompute: embeddings, attention maps, pair tracks and reports.
`config.toml` at the root of the repository sets the path of each folder.
None of these files are in git.
The packages `wp3-results-meta`, `wp3-pooled-*`, `wp3-nucleotide-*`,
`wp3-maps-*` and `wp3-pair-*` unpack into this folder.

| Folder or file                                  | Content                                                                         | Size   |
| ----------------------------------------------- | ------------------------------------------------------------------------------- | ------ |
| `precomputed/`                                  | pooled embeddings, one vector per sequence and layer                            | 23 GB  |
| `precomputed_nucleotide/`                       | per-nucleotide embeddings                                                       | 31 GB  |
| `precomputed_maps/`                             | attention maps and pair tracks of the structure sets                            | 70 GB  |
| `reports/`                                      | scores, probes, layer and head selections                                       | 0.2 GB |
| `MANIFEST.sha256`, `MANIFEST_phase2_nas.sha256` | sha256 of every file                                                            |        |
| `README_outputs.md`, `REPORT.md`, `SOURCES.md`  | description of the precompute outputs, results, sources of all data and weights |        |

The manifests list paths relative to the folder of the precompute outputs
(for example `precomputed/...`, `subsets/...`).
`uv run python -m wp3demo.check` maps them to the paths of `config.toml`
(see `README.md` at the root).
