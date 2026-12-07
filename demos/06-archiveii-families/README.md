# Demo 06 · RNA types, length and split design

Does the structure signal hold for every RNA type, and for RNA types that the probe never saw?

## Data

`wang2026/archiveii_nr`: 1,273 RNAs of 9 types (54-510 nt) with comparative secondary structures.

## Models and controls

RNA-FM, structRFM and RibonanzaNet; untrained twins; k-mer control; RNAfold (ViennaRNA).

## Methods

- QC: length, GC and pair density per RNA type.
- PCA of pooled embeddings by RNA type and length; type classifiers against length and GC only.
- Attention F1 per RNA type (head and threshold chosen on the PDB validation set of demo 05).
- Paired/unpaired probe: random split against leave-one-RNA-type-out.

## Data packages

`packages.txt` lists the packages of this demo (7 packages, 8.7 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

The probe section needs about 6 GB of memory.

The notebook reads these folders of `config.toml`: `precomputed/<model>/.../wang2026/archiveii_nr`,
`precomputed_nucleotide/rnafm/.../archiveii_nr`, `precomputed_maps/<model>/.../archiveii_nr`,
`goldstandard/`, `reports/`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/archiveii_families.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/archiveii_families.ipynb
```

Run time: about 1 minute on a laptop CPU.
