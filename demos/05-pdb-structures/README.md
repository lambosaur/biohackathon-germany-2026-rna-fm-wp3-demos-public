# Demo 05 · Base pairs in 3D-derived structures

Do attention maps and per-nucleotide embeddings contain base pairs, and where?

## Data

`wang2026/pdb_ss`: 110 RNA chains from the PDB with base pairs from 3D structures.
VL1 (40 chains) is the validation set; TS
(70 chains) is the test set; TS-Hard is a subset of 15 TS chains.

## Models and controls

RibonanzaNet, structRFM and RNA-FM; the untrained twin of RNA-FM; k-mer window control; RNAfold
(ViennaRNA).

## Methods

- QC: length, GC, pair density, non-canonical pairs, pseudoknots and unresolved nucleotides per chain.
- Attention maps against base pairs: symmetrisation, APC, head and threshold chosen on VL1.
- Structure drawings (forgi) and arc diagrams of found, missed and extra pairs.
- Paired/unpaired probe on per-nucleotide embeddings.
- Per-chain scores against chain properties.

## Data packages

`packages.txt` lists the packages of this demo (8 packages, 3.1 GB as `tar.gz`).
Unpack them at the root of the repository (see `README.md` at the root).

The notebook reads these folders of `config.toml`:
`precomputed_nucleotide/<model>/.../wang2026/pdb_ss`, `precomputed_maps/<model>/.../wang2026/pdb_ss`,
`goldstandard/`, `reports/maps/`, `reports/position/`.

## Run

```sh
uv sync
uv run jupyter lab notebooks/pdb_structures.ipynb
```

To execute the notebook and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/pdb_structures.ipynb
```

Run time: about 1 minute on a laptop CPU.
