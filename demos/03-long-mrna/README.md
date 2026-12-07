# Demo 03 · A short 5'UTR inside a long mRNA

Does mean pooling over a long constant sequence hide the signal of a short variable 5'UTR?

## Data

`mRNABench/mrl-sample-varying`: reporter mRNAs of 830-905 nt and their MRL (Sample et al. 2019).
Only the 5'UTR varies; the eGFP coding sequence and the 3' end are the same in every sequence.

## Models and controls

RNA-FM, UTR-LM and Orthrus 4-track, each with its untrained twin;
k-mer control over the full sequence and over the 5'UTR only.

## Methods

- QC: WP1 QC table; constant and variable parts; covariates of the 5'UTR.
- Context length of each model: full input, truncation or chunking.
- PCA maps; ridge probes per layer against a covariate-only model and a 5'UTR-only k-mer count.
- Stratification by 5'UTR length (the variable fraction of the sequence).

## Data packages

`packages.txt` lists the packages of this demo (6 packages, 3.1 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

structRFM reads at most 512 nt.
Its truncated and chunked variants are in the optional package
`wp3-pooled-mRNABench-mrl-sample-varying-structrfm.tar.gz` (5.6 GB).
Without it, the notebook runs without structRFM.

The notebook reads these folders of `config.toml`:
`precomputed/<model>/.../mRNABench/mrl-sample-varying`, `subsets/`, `inputs/`, `covariates/`,
`wp1_qc`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/long_mrna_mrl.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/long_mrna_mrl.ipynb
```

Run time: about 3 minutes on a laptop CPU.
