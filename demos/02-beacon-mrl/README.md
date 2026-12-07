# Demo 02 · 5'UTR mean ribosome load

What do embeddings know about translation that simple 5'UTR rules do not explain?

## Data

`BEACON/MeanRibosomeLoading`: 5'UTRs of 25-100 nt and their mean ribosome load (MRL, regression).
The data comes from a reporter assay (Sample et al. 2019).

## Models and controls

UTR-LM, RNA-FM and Orthrus 4-track, each with its untrained twin; k-mer control.

## Methods

- QC: WP1 QC table; 5'UTR covariates (length, GC, uAUG, out-of-frame uAUG, closed uORF).
- PCA maps and the correlation of the first 10 principal components with each covariate.
- Ridge probes per layer against a covariate-only model.
- What the embedding adds: residual target, embedding plus covariates, LEACE.
- Stratification: 5'UTRs without a uAUG.

## Data packages

`packages.txt` lists the packages of this demo (6 packages, 3.1 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

The notebook reads these folders of `config.toml`:
`precomputed/<model>/.../BEACON/MeanRibosomeLoading`, `subsets/`, `inputs/`, `covariates/`, `wp1_qc`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/beacon_mrl.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/beacon_mrl.ipynb
```

Run time: about 2 minutes on a laptop CPU.
