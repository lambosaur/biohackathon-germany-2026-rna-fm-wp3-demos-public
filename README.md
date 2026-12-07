# WP3 teaching demos: interpreting RNA foundation models

Six notebooks that show how to interpret RNA foundation models together with the quality of the data.
They belong to work package 3 (interpretability) of the project
[Benchmarking and interpreting RNA foundation models](https://github.com/genomic-benchmarks/biohackathon-germany-2026-rna-fm)
at the 5th BioHackathon Germany (7-11 December 2026).

A map that separates two classes, or a probe with a high score,
does not show that a model learned biology.
The same result can come from GC content, sequence length,
a reporter library or a family that is in the training data.
Each demo takes one dataset, finds its shortcuts with quality checks (QC),
and then applies interpretation methods next to controls that expose these shortcuts.
The notebooks show _why_ each step is necessary and _how_ to apply it.
During the hackathon, we turn these steps into one library.

The notebooks are executed: you can read the results on GitHub without the data.

## Quick start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone this repository.
3. Get the data packages of one demo and unpack them at the root of the repository
   (see [Get the data](#get-the-data)).
4. Start the demo:

```sh
cd demos/01-planted-gc
uv sync
uv run jupyter lab notebooks/
```

## Demos

| Demo                    | Dataset                                                  | Main question                                                    |
| ----------------------- | -------------------------------------------------------- | ---------------------------------------------------------------- |
| `01-planted-gc`         | planted_gc, planted_gc_matched (synthetic, known answer) | Does the model see the planted motif, or only GC content?        |
| `02-beacon-mrl`         | BEACON MeanRibosomeLoading (5'UTR, 25-100 nt)            | What do embeddings know about translation beyond 5'UTR rules?    |
| `03-long-mrna`          | mRNABench mrl-sample-varying (830-905 nt)                | Does a long constant sequence hide a short variable 5'UTR?       |
| `04-beacon-isoform`     | BEACON Isoform (186 nt, several reporter libraries)      | What remains of a probe within one reporter library?             |
| `05-pdb-structures`     | PDB secondary-structure set (VL1, TS, TS-Hard)           | Do attention maps and embeddings contain base pairs?             |
| `06-archiveii-families` | ArchiveII-Nr (1,273 RNAs of 9 types)                     | Does the structure signal hold for every RNA type and new types? |

Start with demo 01: it defines the terms that the other demos use.
Demos 05 and 06 are about secondary structure; demo 05 defines their terms.

## Methods across the demos

| Method                                                    | 01  | 02  | 03  | 04  | 05  | 06  |
| --------------------------------------------------------- | --- | --- | --- | --- | --- | --- |
| QC: WP1 QC table or own covariates                        | x   | x   | x   | x   | x   | x   |
| Covariate-only model (the score to beat)                  | x   | x   | x   | x   |     | x   |
| Untrained twin (same architecture, random weights)        | x   | x   | x   | x   | x   | x   |
| k-mer control (counts or a window around each nucleotide) | x   | x   | x   | x   | x   | x   |
| RNAfold (folding without training)                        |     |     |     |     | x   | x   |
| PCA and UMAP maps coloured by label and covariates        | x   | x   | x   | x   |     | x   |
| Linear probe per layer, layer chosen without test data    | x   | x   | x   | x   | x   | x   |
| Remove a confounder: residualising, LEACE                 | x   | x   |     | x   |     |     |
| Scores within groups or per group                         |     | x   | x   | x   | x   | x   |
| Context length: truncation and chunking                   |     |     | x   |     |     |     |
| Attention maps against base pairs (APC, head selection)   |     |     |     |     | x   | x   |
| Structure drawings and arc diagrams                       |     |     |     |     | x   |     |
| Random split against held-out RNA types                   |     |     |     |     |     | x   |

## The pipeline

All demos follow the same seven steps.
The library of the hackathon formalises them.

1. **Describe.**
   Look at the data, the splits and the QC flags.
2. **Baseline.**
   Fit a covariate-only model: its test score is the bar that an embedding must beat.
3. **Controls.**
   Apply each method also to the untrained twin and to a k-mer control (and RNAfold for structure).
4. **Select on validation, test once.**
   Choose the layer, head, threshold and ridge strength without the test data.
5. **Interpret.**
   Draw maps, fit probes, read attention maps.
6. **Remove or stratify the confounder.**
   Use matched data, residualising, LEACE, scores within groups or held-out groups.
7. **Report per group.**
   Give scores per library, RNA type or length bin, with intervals.

## Get the data

The data is not in git.
It comes as `tar.gz` packages in this Google Drive folder:
<https://drive.google.com/drive/folders/1mSvwqSG04JNfZkG3wGcajeFTqxif-77K>

Each demo needs only some packages.
`demos/<demo>/packages.txt` lists them.

| Demo                    | Packages | Download |
| ----------------------- | -------- | -------- |
| `01-planted-gc`         | 8        | 0.5 GB   |
| `02-beacon-mrl`         | 6        | 3.1 GB   |
| `03-long-mrna`          | 6        | 3.1 GB   |
| `04-beacon-isoform`     | 5        | 2.9 GB   |
| `05-pdb-structures`     | 8        | 3.1 GB   |
| `06-archiveii-families` | 7        | 8.7 GB   |

Every demo needs `wp3-data.tar.gz` and `wp3-results-meta.tar.gz`.
All 109 packages together are 119 GB (133 GB unpacked).

1. Download the packages of your demo, for example with a web browser.
   A command-line tool such as [gdown](https://github.com/wkentaro/gdown) also works.
2. Optional: compare the files with `SHA256SUMS` from the same folder:
   `shasum -a 256 -c --ignore-missing SHA256SUMS`
   (on Linux: `sha256sum -c --ignore-missing SHA256SUMS`).
3. Unpack each package at the root of this repository:

```sh
for f in /path/to/downloads/wp3-*.tar.gz; do tar -xzf "$f" -C /path/to/this/repository; done
```

The paths in the packages start with `data/` or `precomputed_results/`.
These are the default paths of `config.toml`, so no change is necessary.
The packages do not overlap, so you can add packages later.

Check the data from a demo folder:

```sh
cd demos/01-planted-gc
uv sync
uv run python -m wp3demo.check            # paths and files; files of the other demos count as missing
uv run python -m wp3demo.check --sha256   # also the checksums (slow: reads every file)
```

If you change `MODEL` or `LAYER` in a notebook, the notebook can need more packages.
A missing file shows as `MISSING` in the first output of the notebook, or as a `FileNotFoundError`.
The `README.md` of the Drive folder describes all packages.

## Folder layout

```text
./
├── README.md
├── config.toml               data paths, relative to this folder
├── data/                     input data: subsets, inputs, covariates, goldstandard, wp1_qc
├── precomputed_results/      embeddings, attention maps, reports
├── figures/                  PNG files of the notebooks (if SAVE_FIGURES = True)
├── wp3demo/                  shared helpers (Python package)
└── demos/
    ├── 01-planted-gc/
    │   ├── README.md         question, data, models, run time
    │   ├── packages.txt      data packages of this demo
    │   ├── notebooks/        <name>.py (Jupytext) and <name>.ipynb (executed)
    │   ├── pyproject.toml    environment of this demo
    │   └── uv.lock
    └── ...
```

Git holds the code, the notebooks, `config.toml`, the READMEs and the WP1 QC table (234 kB).

## Run a demo

```sh
cd demos/01-planted-gc
uv sync
uv run jupyter lab notebooks/
```

`uv sync` makes the environment `.venv/` of the demo from `uv.lock`.
Each demo has its own environment, so a change in one demo does not affect the others.
The `uv.lock` files are universal: they hold the wheels for Linux and macOS (arm64 included).
Demos 05 and 06 build forgi from source during `uv sync`.
This needs a C compiler (on macOS: `xcode-select --install`).

To execute a notebook without Jupyter Lab and keep the outputs:

```sh
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

### Work without internet

The notebooks read only local files.
Only `uv sync` needs the internet.
Run it once for all demos while you are online:

```sh
for d in demos/*/; do (cd "$d" && uv sync --frozen); done
```

After that, `uv run --frozen jupyter lab notebooks/` starts without internet.

### Edit a notebook

Each notebook is a pair: `notebooks/<name>.py`
(Jupytext percent format, easy to diff) and `notebooks/<name>.ipynb` (executed, with outputs).
After you edit one file, run `uv run jupytext --sync notebooks/*.py` to update the other one.

### Parameters

Every notebook has a Parameters section with `MODEL` and `LAYER` (and `HEAD` in demo 05).
Set `SAVE_FIGURES = True` there to save the figures in `figures/<demo>/`.
The functions of `wp3demo.data` load any model, checkpoint and dataset of the data folders:

```python
from wp3demo import config, data

print(config.summary())  # the paths of config.toml, OK or MISSING
data.models()  # model folders
data.checkpoints("rnafm")  # trained tag first, then random-seed0
emb = data.pooled("rnafm", data.trained("rnafm"), "BEACON", "MeanRibosomeLoading", "test")
cov = data.covariates("BEACON", "MeanRibosomeLoading", "test")
```

## config.toml

`config.toml` gives one path for each data folder.
A relative path starts at the folder of `config.toml`; an absolute path is also correct.
The notebooks and `wp3demo` read paths only from this file.
To keep the data in another place, change the paths in `config.toml`,
or set `WP3_CONFIG` to the path of another file before you start Jupyter.

## Known issues

- Trained Orthrus, layers `body_1` to `body_5`:
  the pooled values are about 1e10 to 1e11 in all 512 dimensions,
  and `body_2` to `body_5` are identical to float32 precision.
  `stem`, `body_6` and the untrained twin are normal.
  We do not know if this is a property of the model or an error of the extraction.
  Do not draw conclusions about these Orthrus layers.
- The training data of eFold and RibonanzaNet can overlap the PDB and ArchiveII structures of demos 05
  and 06.
  We did not check this.

## Sources and licences

### Models

The embeddings and attention maps come from these checkpoints.
"Untrained twin" is the same architecture with random weights (seed 0, tag `random-seed0`).

| Model           | Weights (pinned revision)                                                  | Licence    |
| --------------- | -------------------------------------------------------------------------- | ---------- |
| RNA-FM          | Hugging Face `cuhkaih/rnafm` @ `91d4a46d`, file `RNA-FM_pretrained.pth`    | Apache-2.0 |
| structRFM       | Hugging Face `heqin-zhu/structRFM` @ `5fca714b`                            | MIT        |
| UTR-LM          | GitHub `a96123155/UTR-LM` @ `b77b589b`, ESM2 6-layer pretrained weights    | GPL-3.0    |
| RibonanzaNet    | Kaggle dataset `shujun717/ribonanzanet-weights` v7, file `RibonanzaNet.pt` | MIT        |
| eFold           | GitHub `rouskinlab/eFold` @ `4e146fe9`, `efold/resources/efold_weights.pt` | MIT        |
| Orthrus 4-track | Hugging Face `antichronology/orthrus-4-track` @ `1326c689`                 | MIT        |
| k-mer control   | k-mer frequencies (k = 1 to 4), no weights                                 | -          |

### Data

- BEACON MeanRibosomeLoading and Isoform, mRNABench mrl-sample-varying:
  Hugging Face datasets `genomic-benchmarks/BEACON` @ `adb095d6`
  and `genomic-benchmarks/mRNABench` @ `d2fd198c`.
- planted_gc and planted_gc_matched:
  generated from a fixed seed by the dataset recipes of the
  [hackathon repository](https://github.com/genomic-benchmarks/biohackathon-germany-2026-rna-fm).
- PDB secondary-structure sets (VL1, TS, TS-Hard) and ArchiveII-Nr: Wang et al., Brief Bioinform 2026,
  doi [10.1093/bib/bbag098](https://doi.org/10.1093/bib/bbag098), Zenodo record 18218776 (CC-BY-4.0).
  The PDB sets come from Zhang et al., NAR 2024,
  doi [10.1093/nar/gkad1031](https://doi.org/10.1093/nar/gkad1031).
- ArchiveII base pairs: Sloma and Mathews, RNA 2016,
  doi [10.1261/rna.053694.115](https://doi.org/10.1261/rna.053694.115).
- The package `wp3-results-meta.tar.gz` holds `precomputed_results/SOURCES.md` with the full commits,
  URLs and sha256 of every input.

### Code and other files

- `data/wp1_qc/combined_classes_results.csv`: WP1 QC results, Zenodo,
  doi [10.5281/zenodo.23324188](https://doi.org/10.5281/zenodo.23324188), CC-BY-4.0.
  See `data/README.md`.
- `wp3demo.qc` reads this table.
  Its reader is adapted from
  [genomic-benchmarks-data](https://github.com/genomic-benchmarks/genomic-benchmarks-data)
  (Apache-2.0).
  The docstring gives the source file, the commit and the changes.
- Some plotting functions in `wp3demo.pooled`
  and `wp3demo.structure` are adapted from [lambosaur/pylbsr](https://github.com/lambosaur/pylbsr)
  (MIT, copyright Lambert Moyon).
  Each function names its source file and commit.
  The demos do not import pylbsr.
- forgi (GPL-3.0) and ViennaRNA (ViennaRNA licence) draw and fold the structures in demos 05
  and 06. uv installs them; they are not part of this repository.

## Licence

The code and the notebooks are under the Apache License 2.0 (see `LICENSE`).
