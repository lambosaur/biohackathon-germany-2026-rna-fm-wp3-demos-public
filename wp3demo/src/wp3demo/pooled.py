"""Helpers for the pooled-embedding teaching notebooks (demos 01-04).

A pooled embedding is one vector per sequence and layer (the mean over nucleotide
positions). The functions here load such vectors with ``wp3demo.data``, fit linear probes
per layer, build covariate-only baselines, remove a confounder from the vectors
(residualising, LEACE), compute sequence features of 5'UTRs and draw PCA/UMAP panels.

Rules that every function follows:

- The train split fits every model and every transformation (standardising, PCA for the
  probe, residualising, LEACE).
- The validation split chooses the ridge strength (alpha) and the layer.
- The test split is scored once, at the chosen layer and alpha.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score

from . import data

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection
    from matplotlib.figure import Figure
    from sklearn.decomposition import PCA

SPLITS = ("train", "val", "test")
ALPHAS = 10.0 ** np.arange(-2, 7)  # 0.01 ... 1e6
SEED = 0
METRIC = {"binary": "auroc", "continuous": "r2"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def subsample_ids(n: int, max_rows: int | None, seed: int = SEED) -> np.ndarray:
    """Sorted row indices: all rows, or ``max_rows`` rows drawn without replacement."""
    if max_rows is None or n <= max_rows:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))


def load_split(
    model: str,
    checkpoint: str,
    collection: str,
    dataset: str,
    split: str,
    max_rows: int | None = None,
    seed: int = SEED,
) -> dict:
    """Pooled vectors and covariates of one split, in the same row order.

    Returns a dict: ``X`` float32 (n, layers, d), ``layer`` (names), ``cov`` (DataFrame),
    ``seq`` (Series of sequences). ``max_rows`` keeps a random subset (fixed seed).
    """
    z = data.pooled(model, checkpoint, collection, dataset, split)
    cov = data.covariates(collection, dataset, split)
    seq = data.sequences(collection, dataset, split)
    if not (np.asarray(z["id"]) == cov["id"].to_numpy()).all():
        raise ValueError("embedding ids and covariate ids differ")
    if not (seq["id"].to_numpy() == cov["id"].to_numpy()).all():
        raise ValueError("sequence ids and covariate ids differ")
    keep = subsample_ids(len(cov), max_rows, seed)
    return {
        "X": z["X"][keep],
        "layer": [str(x) for x in z["layer"]],
        "cov": cov.iloc[keep].reset_index(drop=True),
        "seq": seq["sequence"].iloc[keep].reset_index(drop=True),
    }


def load(
    model: str,
    checkpoint: str,
    collection: str,
    dataset: str,
    splits: Sequence[str] = SPLITS,
    max_rows: dict | None = None,
    seed: int = SEED,
) -> dict:
    """``load_split`` for several splits: {split: dict}. ``max_rows`` maps split -> cap."""
    max_rows = max_rows or {}
    return {
        s: load_split(model, checkpoint, collection, dataset, s, max_rows.get(s), seed)
        for s in splits
    }


def checkpoint_tag(model: str, which: str) -> str:
    """The checkpoint tag for ``which`` = "trained" or "random"."""
    return data.trained(model) if which == "trained" else data.RANDOM


def layer_index(layers: list[str], layer: str | int) -> int:
    """Position of a layer given by name ("body_6"), by number, or "last"."""
    if layer == "last":
        return len(layers) - 1
    if isinstance(layer, (int, np.integer)):
        return int(layer)
    return layers.index(layer)


# ---------------------------------------------------------------------------
# Standardising, ridge probes, metrics
# ---------------------------------------------------------------------------


def standardise(x_train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Each matrix minus the train mean, divided by the train standard deviation.

    Works in float64 (Orthrus activations reach 1e11) and returns float64.
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    mean, sd = x_train.mean(0), x_train.std(0)
    sd[sd == 0] = 1.0
    return [(np.asarray(x, dtype=np.float64) - mean) / sd for x in (x_train, *others)]


def score(kind: str, y: np.ndarray, pred: np.ndarray) -> float:
    """AUROC for a binary label, R^2 for a continuous target."""
    if kind == "binary":
        return float(roc_auc_score(y, pred))
    return float(r2_score(y, pred))


def bootstrap_ci(
    kind: str, y: np.ndarray, pred: np.ndarray, n: int = 200, seed: int = SEED
) -> tuple[float, float]:
    """95% bootstrap interval of the test score (rows resampled with replacement)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        rows = rng.integers(0, len(y), len(y))
        if kind == "binary" and len(np.unique(y[rows])) < 2:
            continue
        vals.append(score(kind, y[rows], pred[rows]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _ridge_path(
    x_fit: np.ndarray, y: np.ndarray, alphas: np.ndarray = ALPHAS
) -> tuple[np.ndarray, float]:
    """Ridge coefficients for every alpha from one eigendecomposition.

    x_fit is standardised (mean 0). Returns (coef (d, n_alphas), intercept).
    """
    y = np.asarray(y, dtype=np.float64)
    ym = y.mean()
    xtx = x_fit.T @ x_fit
    evals, evecs = np.linalg.eigh(xtx)
    evals = np.clip(evals, 0, None)
    proj = evecs.T @ (x_fit.T @ (y - ym))
    coef = np.stack([evecs @ (proj / (evals + a)) for a in alphas], axis=1)
    return coef, ym


def fit_probe(
    kind: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *others: np.ndarray,
    alphas: np.ndarray = ALPHAS,
) -> dict:
    """Ridge probe: fit on train, choose alpha on validation, predict the other matrices.

    A binary label is fitted as 0/1 by ridge regression (a linear probability model);
    AUROC only needs the ranking of the predictions.
    Returns dict(alpha, val, pred_val, preds (one per matrix in ``others``)).
    """
    xs = standardise(x_train, x_val, *others)
    coef, b = _ridge_path(xs[0], y_train, alphas)
    val_pred = xs[1] @ coef + b
    val_scores = [score(kind, y_val, val_pred[:, i]) for i in range(len(alphas))]
    best = int(np.nanargmax(val_scores))
    preds = [x @ coef[:, best] + b for x in xs[2:]]
    return {
        "alpha": float(alphas[best]),
        "val": float(val_scores[best]),
        "pred_val": val_pred[:, best],
        "preds": preds,
    }


def probe_layers(Xs: dict, ys: dict, kind: str, layers: list[str]) -> pd.DataFrame:
    """One probe per layer. Xs: {split: (n, layers, d)}; ys: {split: (n,)}.

    Returns one row per layer: layer, alpha, val, test. The column ``chosen`` marks the
    layer with the best validation score. The test column is shown for every layer
    so that students can see it, but only the chosen row is the reported result.
    """
    rows = []
    for li, name in enumerate(layers):
        r = fit_probe(
            kind, Xs["train"][:, li], ys["train"], Xs["val"][:, li], ys["val"], Xs["test"][:, li]
        )
        rows.append(
            {
                "layer": name,
                "layer_index": li,
                "alpha": r["alpha"],
                "val": r["val"],
                "test": score(kind, ys["test"], r["preds"][0]),
            }
        )
    out = pd.DataFrame(rows)
    out["chosen"] = out["val"] == out["val"].max()
    # one chosen layer only (first of equal scores)
    out.loc[out.index[out["chosen"]][1:], "chosen"] = False
    return out


def probe_at(kind: str, Xs: dict, ys: dict, li: int | None = None, ci: bool = True) -> dict:
    """Probe at one layer (``li``) or on 2-D feature matrices (``li`` = None).

    Returns dict(alpha, val, test, ci_low, ci_high, pred_test).
    """
    get = (lambda s: Xs[s]) if li is None else (lambda s: Xs[s][:, li])
    r = fit_probe(kind, get("train"), ys["train"], get("val"), ys["val"], get("test"))
    pred = r["preds"][0]
    out = {
        "alpha": r["alpha"],
        "val": r["val"],
        "test": score(kind, ys["test"], pred),
        "pred_test": pred,
    }
    if ci:
        out["ci_low"], out["ci_high"] = bootstrap_ci(kind, np.asarray(ys["test"]), pred)
    return out


def covariate_matrix(cov: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """The named covariate columns as a float matrix (n, k)."""
    return cov[columns].to_numpy(dtype=np.float64)


# ---------------------------------------------------------------------------
# Removing a confounder
# ---------------------------------------------------------------------------


def residualise(Xs: dict, Cs: dict) -> dict:
    """Removes the part of every feature that a linear function of the covariates explains.

    Xs: {split: (n, d)}; Cs: {split: (n, k)}. The regression of X on C (with intercept) is
    fitted on train and subtracted in every split. Returns {split: (n, d)} float64.
    """
    cs = standardise(Cs["train"], *[Cs[s] for s in Xs if s != "train"])
    cmap = dict(zip(["train"] + [s for s in Xs if s != "train"], cs))
    xtr = np.asarray(Xs["train"], dtype=np.float64)
    A = np.column_stack([np.ones(len(xtr)), cmap["train"]])
    B, *_ = np.linalg.lstsq(A, xtr, rcond=None)
    out = {}
    for s, x in Xs.items():
        As = np.column_stack([np.ones(len(x)), cmap[s]])
        out[s] = np.asarray(x, dtype=np.float64) - As @ B
    return out


def residualise_target(ys: dict, Cs: dict) -> dict:
    """The target minus its linear prediction from the covariates (fitted on train)."""
    r = residualise({s: np.asarray(y, dtype=np.float64)[:, None] for s, y in ys.items()}, Cs)
    return {s: v[:, 0] for s, v in r.items()}


class Leace:
    """LEACE: LEAst-squares Concept Erasure (Belrose et al. 2023, closed form).

    After ``fit(X, Z)`` on train, ``transform(X)`` returns vectors that have zero
    covariance with every column of Z. No linear probe can then predict Z better than a
    constant on the fitting data. LEACE changes the vectors as little as possible
    (in the metric of the feature covariance).
    """

    def __init__(self, tol: float = 1e-8) -> None:
        self.tol = tol

    def fit(self, X: np.ndarray, Z: np.ndarray) -> Leace:
        X = np.asarray(X, dtype=np.float64)
        Z = np.asarray(Z, dtype=np.float64).reshape(len(X), -1)
        self.mean_ = X.mean(0)
        xc, zc = X - self.mean_, Z - Z.mean(0)
        sxx = xc.T @ xc / len(X)
        sxz = xc.T @ zc / len(X)
        evals, evecs = np.linalg.eigh(sxx)
        keep = evals > self.tol * evals.max()
        v, e = evecs[:, keep], evals[keep]
        W = v @ np.diag(e**-0.5) @ v.T  # whitening (pseudo-inverse square root)
        W_inv = v @ np.diag(e**0.5) @ v.T  # its inverse on the same subspace
        u, s, _ = np.linalg.svd(W @ sxz, full_matrices=False)
        u = u[:, s > self.tol * max(s.max(), 1e-300)]
        P = u @ u.T  # projection onto the concept directions
        self.proj_ = W_inv @ P @ W  # x' = x - proj (x - mean)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X - (X - self.mean_) @ self.proj_.T


def leace_erase(Xs: dict, Zs: dict) -> dict:
    """LEACE fitted on train, applied to every split. Xs: {split: (n, d)}; Zs: {split: (n, k)}."""
    xs = standardise(Xs["train"], *[Xs[s] for s in Xs if s != "train"])
    xmap = dict(zip(["train"] + [s for s in Xs if s != "train"], xs))
    eraser = Leace().fit(xmap["train"], Zs["train"])
    return {s: eraser.transform(x) for s, x in xmap.items()}


# ---------------------------------------------------------------------------
# Sequence features
# ---------------------------------------------------------------------------

STOPS = ("TAA", "TAG", "TGA")


def utr_features(seqs: Iterable[str], utr_end: Sequence[int] | None = None) -> pd.DataFrame:
    """Sequence features of a 5'UTR that sits in front of a start codon.

    ``utr_end`` is the length of the 5'UTR in each sequence (default: the whole sequence
    is the 5'UTR). The main start codon follows position ``utr_end``.
    Columns:
      utr_length;
      uaug: number of upstream AUG codons (AUG = start codon) in the 5'UTR;
      uaug_any: 1 if the 5'UTR has at least one uAUG;
      uaug_inframe / uaug_outframe: uAUGs in frame / out of frame with the main start codon;
      uorf: uAUGs whose reading frame meets a stop codon inside the 5'UTR (a closed uORF);
      utr_gc: GC fraction of the 5'UTR.
    """
    seqs = [str(s).upper().replace("U", "T") for s in seqs]
    if utr_end is None:
        utr_end = [len(s) for s in seqs]
    rows = []
    for s, end in zip(seqs, utr_end):
        u = s[:end]
        pos = [i for i in range(len(u) - 2) if u[i : i + 3] == "ATG"]
        inframe = [p for p in pos if (end - p) % 3 == 0]
        closed = 0
        for p in pos:
            codons = [u[k : k + 3] for k in range(p + 3, len(u) - 2, 3)]
            closed += any(c in STOPS for c in codons)
        gc = (u.count("G") + u.count("C")) / max(len(u), 1)
        rows.append(
            {
                "utr_length": len(u),
                "uaug": len(pos),
                "uaug_any": int(len(pos) > 0),
                "uaug_inframe": len(inframe),
                "uaug_outframe": len(pos) - len(inframe),
                "uorf": closed,
                "utr_gc": gc,
            }
        )
    return pd.DataFrame(rows)


def kmer_counts(seqs: Iterable[str], k_max: int = 4) -> np.ndarray:
    """k-mer frequencies (k = 1..k_max, all 4^k words per k, each block sums to 1)."""
    alphabet = "ACGT"
    blocks = []
    lut = np.full(256, -1, dtype=np.int64)
    for i, a in enumerate(alphabet):
        lut[ord(a)] = i
    codes = [
        lut[np.frombuffer(str(s).upper().replace("U", "T").encode(), dtype=np.uint8)] for s in seqs
    ]
    for k in range(1, k_max + 1):
        M = np.zeros((len(codes), 4**k))
        for r, c in enumerate(codes):
            if len(c) < k:
                continue
            idx = np.zeros(len(c) - k + 1, dtype=np.int64)
            ok = np.ones(len(c) - k + 1, dtype=bool)
            for j in range(k):
                part = c[j : len(c) - k + 1 + j]
                ok &= part >= 0
                idx = idx * 4 + np.clip(part, 0, 3)
            M[r] = np.bincount(idx[ok], minlength=4**k)
        M /= np.maximum(M.sum(1, keepdims=True), 1)
        blocks.append(M)
    return np.hstack(blocks)


# ---------------------------------------------------------------------------
# 2-D maps and plots
# ---------------------------------------------------------------------------


def setup_style() -> None:
    """Matplotlib/seaborn defaults for the notebooks.

    Adapted from pylbsr/src/pylbsr/plotting.py setup_mpl_everything (lambosaur/pylbsr @ c378810):
    whitegrid style, dotted grey grid, Set2 palette; smaller sizes and the default font
    (Arial is often missing on Linux hosts).
    """
    import matplotlib as mpl
    import seaborn as sns

    sns.set_style("whitegrid")
    sns.set_palette("Set2")
    mpl.rcParams.update(
        {
            "grid.linestyle": ":",
            "grid.linewidth": 0.5,
            "grid.color": "grey",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
            "figure.dpi": 100,
            "savefig.dpi": 130,
        }
    )


def make_categorical_palette(category_ids: Iterable, palette: str = "tab10") -> dict:
    """Map a known set of categories to fixed colours (sorted order, no collisions).

    Adapted from pylbsr/src/pylbsr/plotting.py make_categorical_palette (lambosaur/pylbsr @ c378810):
    same logic, default palette tab10 instead of tab20.
    """
    import matplotlib as mpl
    import seaborn as sns

    ids = sorted(category_ids)
    colours = sns.color_palette(palette=palette, n_colors=len(ids))
    return dict(zip(ids, [mpl.colors.rgb2hex(c) for c in colours]))


def pca_fit(X: np.ndarray, n_components: int = 10, seed: int = SEED) -> tuple[PCA, np.ndarray]:
    """PCA of the standardised vectors. Returns (fitted PCA, scores (n, n_components))."""
    from sklearn.decomposition import PCA

    (xs,) = standardise(X)
    p = PCA(n_components=min(n_components, *xs.shape), random_state=seed).fit(xs)
    return p, p.transform(xs)


def pca_2d(X: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """First two principal components of the standardised vectors, and the fraction of
    variance that each explains."""
    p, Y = pca_fit(X, 2, seed)
    return Y, p.explained_variance_ratio_


def pca_axis_labels(
    ax: Axes, variance_ratio: Sequence[float], names: tuple[str, str] = ("PC1", "PC2")
) -> None:
    """Axis labels with the explained variance of each component.

    Label format from pylbsr/src/pylbsr/ml_stats/pca.py plot_samples_pca_2d (lambosaur/pylbsr @ c378810).
    """
    ax.set_xlabel(f"{names[0]} ({100 * variance_ratio[0]:.1f}% variance)", fontsize=7)
    ax.set_ylabel(f"{names[1]} ({100 * variance_ratio[1]:.1f}% variance)", fontsize=7)


def plot_cumulative_variance(pcas: dict, nmax: int = 10, ax: Axes | None = None) -> Axes:
    """Cumulative explained variance against the number of components, one line per PCA.

    Adapted from pylbsr/src/pylbsr/ml_stats/pca.py plot_cumulative_variance_pca
    (lambosaur/pylbsr @ c378810): several PCAs on one axis, matplotlib lines.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3))
    for name, p in pcas.items():
        cum = np.cumsum(p.explained_variance_ratio_)[:nmax]
        ax.plot(np.arange(1, len(cum) + 1), cum, marker="o", ms=3, label=name)
    ax.set_xlabel("number of principal components")
    ax.set_ylabel("cumulative fraction of variance")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    return ax


def plot_score_by_class(
    y_true: np.ndarray,
    score_values: np.ndarray,
    ax: Axes | None = None,
    class_names: tuple[str, str] = ("label 0", "label 1"),
    title: str = "",
) -> Axes:
    """Density of probe scores, split by the true class.

    Adapted from pylbsr/src/pylbsr/ml_stats/roc_prc.py plot_predproba_distributions
    (lambosaur/pylbsr @ c378810): one run only, x range from the data (ridge scores are
    not probabilities).
    """
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    y_true, score_values = np.asarray(y_true), np.asarray(score_values)
    for cls, colour in ((1, "#cf385b"), (0, "#43b0d0")):
        sns.kdeplot(score_values[y_true == cls], fill=True, alpha=0.3, color=colour, cut=2, ax=ax)
    ax.set_xlabel("probe score")
    ax.set_ylabel("density")
    ax.legend(
        handles=[
            mpatches.Patch(color="#cf385b", alpha=0.5, label=class_names[1]),
            mpatches.Patch(color="#43b0d0", alpha=0.5, label=class_names[0]),
        ],
        fontsize=7,
    )
    ax.set_title(title)
    return ax


def umap_2d(
    X: np.ndarray, seed: int = SEED, n_neighbors: int = 15, min_dist: float = 0.1, n_pca: int = 50
) -> np.ndarray:
    """UMAP of the standardised vectors after PCA to ``n_pca`` dimensions."""
    import warnings

    # tqdm (imported by umap) warns that ipywidgets is not installed; progress bars are not used.
    warnings.filterwarnings("ignore", message="IProgress not found")
    import umap
    from sklearn.decomposition import PCA

    (xs,) = standardise(X)
    xp = PCA(n_components=min(n_pca, xs.shape[1], len(xs) - 1), random_state=seed).fit_transform(xs)
    return umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
        n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(xp)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    return float(stats.spearmanr(a, b).statistic)


def eta2(groups: Sequence, values: Sequence[float]) -> float:
    """Fraction of the variance of ``values`` that the group means explain (0-1)."""
    v = pd.Series(np.asarray(values, dtype=float))
    g = pd.Series(np.asarray(groups))
    total = ((v - v.mean()) ** 2).sum()
    between = v.groupby(g).transform("mean")
    return float(((between - v.mean()) ** 2).sum() / total) if total > 0 else 0.0


def scatter(
    ax: Axes,
    Y: np.ndarray,
    values: Sequence,
    title: str,
    kind: str = "continuous",
    label: str | None = None,
    s: float = 3,
) -> PathCollection:
    """One 2-D map coloured by ``values``: a colour bar (continuous), two colours (binary)
    or one colour per group (category, with a legend)."""
    values = np.asarray(values)
    order = np.random.default_rng(SEED).permutation(len(values))  # no class drawn on top
    if kind == "category":
        pal = make_categorical_palette(set(values.tolist()), "tab10")
        cols = np.array([pal[v] for v in values])
        sc = ax.scatter(Y[order, 0], Y[order, 1], c=cols[order], s=s, rasterized=True)
        import matplotlib.lines as mlines

        ax.legend(
            handles=[
                mlines.Line2D([], [], color=c, marker="o", ls="", ms=3, label=str(k))
                for k, c in pal.items()
            ],
            fontsize=5,
            loc="best",
            framealpha=0.6,
        )
    elif kind == "binary":
        sc = ax.scatter(
            Y[order, 0],
            Y[order, 1],
            c=values[order],
            s=s,
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            rasterized=True,
        )
    else:
        lo, hi = np.percentile(values, [1, 99])
        sc = ax.scatter(
            Y[order, 0],
            Y[order, 1],
            c=values[order],
            s=s,
            cmap="viridis",
            vmin=lo,
            vmax=hi,
            rasterized=True,
        )
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        if label:
            cb.set_label(label, fontsize=7)
        cb.ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


def map_grid(maps: dict, colours: dict, kinds: dict | None = None, panel_size: float = 2.4) -> Figure:
    """A grid of 2-D maps: rows = maps (name -> (n, 2)), columns = colourings
    (name -> values). Each title gives the Spearman correlation of the colouring with
    axis 1 and axis 2 of that map; for a category, eta² (variance of the axis that the
    group means explain)."""
    import matplotlib.pyplot as plt

    kinds = kinds or {}
    fig, axes = plt.subplots(
        len(maps),
        len(colours),
        figsize=(panel_size * len(colours) + 0.6, panel_size * len(maps)),
        squeeze=False,
    )
    for r, (mname, Y) in enumerate(maps.items()):
        for c, (cname, vals) in enumerate(colours.items()):
            k = kinds.get(cname, "continuous")
            if k == "category":
                e = (eta2(vals, Y[:, 0]), eta2(vals, Y[:, 1]))
                t = f"{mname}\n{cname}: eta² axis1 {e[0]:.2f}, axis2 {e[1]:.2f}"
            else:
                rho = (spearman(vals, Y[:, 0]), spearman(vals, Y[:, 1]))
                t = f"{mname}\n{cname}: rho axis1 {rho[0]:+.2f}, axis2 {rho[1]:+.2f}"
            scatter(axes[r, c], Y, vals, t, kind=k)
    fig.tight_layout()
    return fig


def bar_compare(
    ax: Axes,
    table: pd.DataFrame,
    value: str = "test",
    label: str = "name",
    colour: str | None = None,
    lo: str = "ci_low",
    hi: str = "ci_high",
) -> Axes:
    """Horizontal bars of test scores with 95% intervals (one bar per row of ``table``)."""
    t = table.reset_index(drop=True)
    y = np.arange(len(t))
    cols = t[colour] if colour else "tab:blue"
    err = None
    if lo in t and hi in t:
        err = np.vstack([t[value] - t[lo], t[hi] - t[value]]).clip(0)
    ax.barh(y, t[value], xerr=err, color=cols, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(t[label], fontsize=7)
    ax.invert_yaxis()
    return ax


# ---------------------------------------------------------------------------
# Several checkpoints at once
# ---------------------------------------------------------------------------


def add_features(D: dict, extra: Callable[..., pd.DataFrame] | None = None) -> dict:
    """Covariates of every split, with the columns that ``extra(cov, seq)`` returns added."""
    out = {}
    for s, d in D.items():
        cov = d["cov"].reset_index(drop=True)
        if extra is not None:
            cov = pd.concat([cov, extra(cov, d["seq"]).reset_index(drop=True)], axis=1)
        out[s] = cov
    return out


def _scan_layer(x3: list, ys: dict, kinds: dict, alphas: np.ndarray = ALPHAS) -> dict:
    """All targets at one layer from one eigendecomposition.

    x3: [train, val, test] matrices of that layer. Returns {target: (alpha, val, test, pred_test)}.
    """
    xs = standardise(*x3)
    xtx = xs[0].T @ xs[0]
    evals, evecs = np.linalg.eigh(xtx)
    evals = np.clip(evals, 0, None)
    vt_val, vt_test = xs[1] @ evecs, xs[2] @ evecs
    out = {}
    for t, kind in kinds.items():
        y = np.asarray(ys[t]["train"], dtype=np.float64)
        ym = y.mean()
        proj = evecs.T @ (xs[0].T @ (y - ym))
        best = (-np.inf, None, None)
        for a in alphas:
            w = proj / (evals + a)
            v = score(kind, ys[t]["val"], vt_val @ w + ym)
            if v > best[0]:
                best = (v, a, w)
        pred = vt_test @ best[2] + ym
        out[t] = (float(best[1]), float(best[0]), score(kind, ys[t]["test"], pred), pred)
    return out


def layer_scan(
    entries: Sequence[tuple[str, str, str]],
    collection: str,
    dataset: str,
    targets: dict,
    extra: Callable[..., pd.DataFrame] | None = None,
    max_rows: dict | None = None,
    keep: dict | None = None,
    ci: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Probes per layer for several checkpoints and targets.

    entries: list of (name, model, checkpoint tag). targets: {target name: (kind, column)}.
    extra: function (cov, seq) -> DataFrame of more covariate columns.
    keep: {entry name: layer} to return the vectors of that layer ("chosen" = the layer
    chosen for the first target).
    For each target, the validation split chooses alpha per layer and then the layer;
    the test score of the chosen layer is the result (95% bootstrap interval if ``ci``).
    Returns (per-layer table, chosen-layer table, {entry name: {split: (n, d) vectors}}).
    """
    per, chosen, kept = [], [], {}
    keep = keep or {}
    kinds = {t: k for t, (k, _) in targets.items()}
    for name, model, tag in entries:
        D = load(model, tag, collection, dataset, max_rows=max_rows)
        covs = add_features(D, extra)
        layers = D["train"]["layer"]
        ys = {
            t: {s: covs[s][col].to_numpy(dtype=float) for s in SPLITS}
            for t, (_, col) in targets.items()
        }
        res = [
            _scan_layer([D[s]["X"][:, li] for s in SPLITS], ys, kinds) for li in range(len(layers))
        ]
        first_li = None
        for t, kind in kinds.items():
            tab = pd.DataFrame(
                [
                    {
                        "name": name,
                        "target": t,
                        "layer": layers[li],
                        "layer_index": li,
                        "alpha": r[t][0],
                        "val": r[t][1],
                        "test": r[t][2],
                        "n_layers": len(layers),
                    }
                    for li, r in enumerate(res)
                ]
            )
            li = int(tab.val.to_numpy().argmax())
            tab["chosen"] = tab.layer_index == li
            per.append(tab)
            first_li = li if first_li is None else first_li
            a, v, te, pred = res[li][t]
            lo, hi = bootstrap_ci(kind, ys[t]["test"], pred) if ci else (np.nan, np.nan)
            chosen.append(
                {
                    "name": name,
                    "model": model,
                    "checkpoint": tag,
                    "target": t,
                    "metric": METRIC[kind],
                    "layer": layers[li],
                    "alpha": a,
                    "val": v,
                    "test": te,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        if name in keep:
            li = first_li if keep[name] == "chosen" else layer_index(layers, keep[name])
            kept[name] = {s: D[s]["X"][:, li].copy() for s in SPLITS}
            kept[name]["layer"] = layers[li]
        del D
    return pd.concat(per, ignore_index=True), pd.DataFrame(chosen), kept


def covariate_baseline(covs: dict, columns: list[str], kind: str, target: str = "label") -> dict:
    """Probe that sees only the named covariates (same ridge, alpha chosen on validation)."""
    C = {s: covariate_matrix(covs[s], columns) for s in SPLITS}
    ys = {s: covs[s][target].to_numpy(dtype=float) for s in SPLITS}
    r = probe_at(kind, C, ys)
    return {
        "name": "covariates only (" + ", ".join(columns) + ")",
        "target": target,
        "metric": METRIC[kind],
        "layer": "",
        "alpha": r["alpha"],
        "val": r["val"],
        "test": r["test"],
        "ci_low": r["ci_low"],
        "ci_high": r["ci_high"],
    }


def plot_layer_curves(per: pd.DataFrame, target: str, ax: Axes, colours: dict | None = None) -> Axes:
    """Validation score per layer (x = relative depth, 0 = stem, 1 = last layer).

    A one-layer feature set (the k-mer control) is a horizontal line. The open circle
    marks the layer that the validation split chose.
    """
    t = per[per.target == target]
    for name, d in t.groupby("name", sort=False):
        c = (colours or {}).get(name)
        ls = "--" if "untrained" in name else "-"
        if len(d) == 1:
            ax.axhline(d.val.iloc[0], color=c, ls=":", lw=1.2, label=name)
            continue
        x = d.layer_index / (len(d) - 1)
        ax.plot(x, d.val, ls=ls, marker=".", color=c, label=name)
        ch = d[d.chosen].iloc[0]
        ax.plot(ch.layer_index / (len(d) - 1), ch.val, "o", mfc="none", color=c, ms=8)
    ax.set_xlabel("relative layer depth (0 = stem, 1 = last layer)")
    ax.set_ylabel("validation score")
    return ax


def one_hot(values: Sequence, categories: Sequence) -> np.ndarray:
    """0/1 matrix (n, len(categories)), one column per category."""
    values = np.asarray(values)
    return np.column_stack([(values == c).astype(float) for c in categories])
