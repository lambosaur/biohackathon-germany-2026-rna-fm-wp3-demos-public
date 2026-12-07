# Demo 01 · Planted motif and GC content

Does a model see a planted motif, or only the GC content that comes with it?

## Data

`denbi-rna-fm/planted_gc` and `denbi-rna-fm/planted_gc_matched`: synthetic sequences of about 200 nt.
The label is 1 if the sequence carries the motif UGCAUG.
In `planted_gc`, GC content differs between the two classes on purpose.
In `planted_gc_matched`, both classes have the same GC content.

## Models and controls

RNA-FM and structRFM, each with its untrained twin; k-mer control (k = 1 to 4).

## Methods

- QC: GC-only and length-only probes.
- PCA and UMAP maps coloured by label and GC content.
- Linear probes per layer, layer chosen on the validation split.
- GC removal: residualising and LEACE.

## Data packages

`packages.txt` lists the packages of this demo (8 packages, 0.5 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

The notebook reads these folders of `config.toml`: `precomputed/<model>/.../denbi-rna-fm/planted_gc*`,
`subsets/`, `inputs/`, `covariates/`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/planted_gc.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/planted_gc.ipynb
```

Run time: about 2 minutes on a laptop CPU.
