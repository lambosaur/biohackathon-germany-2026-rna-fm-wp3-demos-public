# Demo 04 · The reporter library as a confounder

What remains of a probe when we remove the differences between reporter libraries?

## Data

`BEACON/Isoform`: 186-nt 3'UTR sequences and the fraction of mRNAs
that end at the proximal polyadenylation site.
The sequences come from several reporter libraries (APARENT study, Bogard et al. 2019).

## Models and controls

RNA-FM and Orthrus 4-track, each with its untrained twin; k-mer control.

## Methods

- QC: WP1 QC table; label, GC content and polyadenylation signals per library.
- Library-only model; PCA maps with eta² of the library.
- Ridge probes per layer, overall and within a library.
- Library erasure (LEACE) and scores per library.

## Data packages

`packages.txt` lists the packages of this demo (5 packages, 2.9 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

The notebook reads these folders of `config.toml`: `precomputed/<model>/.../BEACON/Isoform`,
`subsets/`, `inputs/`, `covariates/`, `wp1_qc`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/beacon_isoform.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/beacon_isoform.ipynb
```

Run time: about 1 to 2 minutes on a laptop CPU.
