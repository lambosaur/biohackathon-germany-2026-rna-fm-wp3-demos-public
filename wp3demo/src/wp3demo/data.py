"""Load the precomputed WP3 files for the teaching notebooks.

All paths come from config.toml at the root of the repository (see
``wp3demo.config``). Set WP3_CONFIG to use another config file.

Every function returns numpy arrays or pandas tables. Rows are always in the
order of ``subsets/<collection>/<dataset>/<major>/<split>.ids.txt``.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .config import path as _p

RANDOM = "random-seed0"


def subsets() -> pd.DataFrame:
    """The subset index: one row per collection, dataset, split."""
    return pd.read_csv(_p("subsets") / "index.tsv", sep="\t")


def _row(collection: str, dataset: str, split: str) -> pd.Series:
    idx = subsets()
    hit = idx[(idx.collection == collection) & (idx.dataset == dataset) & (idx.split == split)]
    if len(hit) != 1:
        raise KeyError(f"no subset {collection}/{dataset}/{split}")
    return hit.iloc[0]


def models() -> list[str]:
    """Model folders under precomputed/ (k-mer included)."""
    return sorted(p.name for p in _p("precomputed").iterdir() if p.is_dir())


def checkpoints(model: str, variants: bool = False) -> list[str]:
    """Checkpoint tags of one model, trained first, then random-seed0.

    Tags with ``__`` are long-sequence variants (``<tag>__chunk-w512-o64``,
    ``<tag>__trunc-w512``). They are left out unless
    ``variants`` is True.
    """
    tags = sorted(
        p.name
        for p in (_p("precomputed") / model).iterdir()
        if p.is_dir() and "__smoke" not in p.name and (variants or "__" not in p.name)
    )
    return sorted(tags, key=lambda t: (t.startswith(RANDOM), t))


def trained(model: str) -> str:
    """The checkpoint tag of the trained weights (the first tag that is not random-seed0)."""
    return next(t for t in checkpoints(model) if not t.startswith(RANDOM))


def exists(top: str, model: str, checkpoint: str, collection: str, dataset: str, split: str) -> bool:
    """True if ``top`` (``precomputed`` or ``precomputed_nucleotide``) holds this subset."""
    return (_emb_dir(top, model, checkpoint, collection, dataset, split) / "run.json").exists()


def sequences(collection: str, dataset: str, split: str) -> pd.DataFrame:
    """Columns id, sequence."""
    r = _row(collection, dataset, split)
    path = _p("inputs") / collection / dataset / r.major_version / f"{split}.tsv.gz"
    with gzip.open(path, "rt") as f:
        return pd.read_csv(f, sep="\t", dtype={"id": str, "sequence": str})


def covariates(collection: str, dataset: str, split: str) -> pd.DataFrame:
    """Columns id, split, length, gc, label (if any) and dataset-specific columns."""
    r = _row(collection, dataset, split)
    return pd.read_csv(
        _p("covariates") / collection / dataset / r.major_version / f"{split}.tsv.gz", sep="\t"
    )


def _emb_dir(
    top: str, model: str, checkpoint: str, collection: str, dataset: str, split: str
) -> Path:
    r = _row(collection, dataset, split)
    return _p(top) / model / checkpoint / collection / dataset / r.major_version / split / r.seq_col


def pooled(
    model: str, checkpoint: str, collection: str, dataset: str, split: str, array: str = "embedding"
) -> dict:
    """One vector per sequence and layer.

    Returns a dict: ``id`` (n,), ``layer`` (layer names), ``X`` float32 (n, layers, d).
    ``array="embedding_windowmean"`` reads the mean of per-window means of a chunk variant.
    A variant can hold only some rows of a split: align it with the covariates by ``id``.
    """
    z = np.load(
        _emb_dir("precomputed", model, checkpoint, collection, dataset, split) / "embeddings.npz"
    )
    return {"id": z["id"], "layer": list(z["layer"]), "X": z[array].astype(np.float32)}


def nucleotide(
    model: str,
    checkpoint: str,
    collection: str,
    dataset: str,
    split: str,
    layers: list[str] | None = None,
) -> dict:
    """One vector per nucleotide and layer.

    Returns a dict: ``id`` (n,), ``layer``, ``X`` float32 (sum of lengths, layers, d),
    ``offset`` (n+1). Sequence k is ``X[offset[k]:offset[k+1]]``. ``layers`` keeps only
    the named layers (the file is still read in full: ArchiveII files reach 5.7 GB).
    """
    z = np.load(
        _emb_dir("precomputed_nucleotide", model, checkpoint, collection, dataset, split)
        / "embeddings.npz"
    )
    names = list(z["layer"])
    X = z["embedding"]
    if layers is not None:
        keep = [names.index(n) for n in layers]
        X, names = X[:, keep], [names[i] for i in keep]
    return {"id": z["id"], "layer": names, "X": X.astype(np.float32), "offset": z["offset"]}


def basepairs(dataset: str) -> dict:
    """Base pairs of ``pdb_ss`` (from 3D structures) or ``archiveii_nr`` (comparative).

    Returns a dict: ``id`` (n,), ``pairs`` list of (m_k, 2) int arrays (0-based, i < j),
    ``resolved`` list of bool arrays (nucleotide present in the structure; all True for
    ArchiveII).
    """
    name = {"pdb_ss": "wang2026_pdb_ss_basepairs.npz", "archiveii_nr": "archiveii_nr_basepairs.npz"}[
        dataset
    ]
    z = np.load(_p("goldstandard") / name)
    po, no = z["pair_offset"], z["nt_offset"]
    return {
        "id": z["id"],
        "pairs": [z["pairs"][po[k] : po[k + 1]] for k in range(len(z["id"]))],
        "resolved": [z["resolved"][no[k] : no[k + 1]] for k in range(len(z["id"]))],
    }


def pair_matrix(length: int, pairs: np.ndarray) -> np.ndarray:
    """Symmetric bool matrix (length, length) with True at every base pair."""
    M = np.zeros((length, length), dtype=bool)
    if len(pairs):
        M[pairs[:, 0], pairs[:, 1]] = True
        M[pairs[:, 1], pairs[:, 0]] = True
    return M


def dot_bracket(length: int, pairs: np.ndarray) -> str:
    """Dot-bracket string. Crossing pairs (pseudoknots) get [], {}, <> in turn."""
    out = ["."] * length
    brackets = ["()", "[]", "{}", "<>"]
    levels: list[list[tuple[int, int]]] = []
    for i, j in sorted(map(tuple, pairs)):
        for lev in levels:
            if all(not (a < i < b < j or i < a < j < b) for a, b in lev):
                lev.append((i, j))
                break
        else:
            levels.append([(i, j)])
    for lev, (o, c) in zip(levels, brackets * 10):
        for i, j in lev:
            out[i], out[j] = o, c
    return "".join(out)


class Maps:
    """Attention maps or pair tracks of one model, checkpoint, dataset and split.

    ``get(k)`` returns sequence k as float32 (L, L, layers, units). ``kind`` is the file
    stem: ``attention`` and ``pair`` (PDB), ``attention_headmean``, ``attention_best``,
    ``regression_attn`` and ``pair`` (ArchiveII).
    """

    def __init__(
        self, model: str, checkpoint: str, dataset: str, split: str, kind: str = "attention"
    ) -> None:
        self.dir = (
            _p("precomputed_maps")
            / model
            / checkpoint
            / "wang2026"
            / dataset
            / "v1"
            / split
            / "sequence"
        )
        if not (self.dir / f"{kind}.npy").exists():
            raise FileNotFoundError(
                f"{self.dir}/{kind}.npy not found (key precomputed_maps of config.toml)"
            )
        self.index = dict(np.load(self.dir / "index.npz"))
        self.data = np.load(self.dir / f"{kind}.npy", mmap_mode="r")
        self.kind = kind

    @property
    def ids(self) -> np.ndarray:
        return self.index["id"]

    def get(self, k: int) -> np.ndarray:
        L = int(self.index["length"][k])
        o = self.index["offset"]
        block = np.asarray(self.data[o[k] : o[k + 1]], dtype=np.float32)
        return (
            block.reshape(L, L, *self.data.shape[1:]) if block.ndim > 1 else block.reshape(L, L, 1, 1)
        )
