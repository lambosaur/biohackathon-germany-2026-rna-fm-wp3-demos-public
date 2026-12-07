"""Helpers for the structure notebooks (demos 05 and 06).

The notebooks read the precomputed files with ``wp3demo.data``.
This module adds what the structure stories need on top of it:

* base-pair bookkeeping: candidate pairs, pair kinds, pseudoknots, multiplets;
* attention maps: symmetrisation, APC (average product correction), thresholding;
* drawings: base-pair matrices, arc diagrams, secondary-structure drawings with forgi
  (ViennaRNA layout as a fallback);
* small probes: paired/unpaired logistic regression and the k-mer window baseline;
* plot style, palettes, PCA scatter, score densities and precision-recall curves.

Some pieces are adapted from Lambert Moyon's library lambosaur/pylbsr (MIT licence,
copyright Lambert Moyon). Each piece names its source file and commit in a comment.
"""

from __future__ import annotations

import colorsys
import contextlib
import io
import json
import logging
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Arc
from scipy import stats

from . import config, data

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import PathCollection
    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import Colormap
    from matplotlib.figure import Figure
    from matplotlib.image import AxesImage
    from sklearn.pipeline import Pipeline

log = logging.getLogger(__name__)
# forgi logs every layout step at INFO; keep only its warnings in the notebook outputs.
logging.getLogger("forgi").setLevel(logging.WARNING)

# Colours of the agreement classes (colour-blind safe, Okabe-Ito).
AGREEMENT_COLORS = {
    "found": "#009E73",  # predicted and in the gold standard (true positive)
    "extra": "#D55E00",  # predicted, not in the gold standard (false positive)
    "missed": "#56B4E9",  # in the gold standard, not predicted (false negative)
}
PSEUDOKNOT_STYLE = {"color": "#CC79A7", "ls": "--", "lw": 1.4}
CANONICAL = {"AU", "UA", "GC", "CG", "GU", "UG"}
WATSON_CRICK = {"AU", "UA", "GC", "CG"}

MODEL_LABELS = {
    "rnafm": "RNA-FM",
    "structrfm": "structRFM",
    "utrlm": "UTR-LM",
    "ribonanzanet": "RibonanzaNet",
    "efold": "eFold",
    "orthrus_4track": "Orthrus 4-track",
    "kmer": "k-mer",
}

# Rainbow probability scale of the RNAfold web server, purple (0) -> red (1).
# Copied from lambosaur/pylbsr PR #8, commit 3660454, src/pylbsr/bio/rna_plot/colors.py
# (MIT, Lambert Moyon).
RNAFOLD_CMAP = mcolors.ListedColormap(
    [mcolors.hsv_to_rgb((0.8 * (1 - x), 0.85, 1.0)) for x in np.linspace(0, 1, 256)], name="rnafold"
)


# ----------------------------------------------------------------------------
# Plot style and palettes
# ----------------------------------------------------------------------------


# Adapted from lambosaur/pylbsr commit c378810, src/pylbsr/plotting.py::setup_mpl_everything
# (MIT, Lambert Moyon): same grid and palette, smaller sizes, no Arial check.
def setup_style(palette: str = "Set2") -> None:
    """Set the matplotlib and seaborn style used by all structure notebooks."""
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.2)
    mpl.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "grid.linestyle": ":",
            "grid.linewidth": 0.5,
            "grid.color": "grey",
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    sns.set_palette(palette)


# Copied from lambosaur/pylbsr commit c378810, src/pylbsr/plotting.py::make_categorical_palette
# (MIT, Lambert Moyon).
def make_categorical_palette(category_ids: Iterable, palette: str = "tab10") -> dict:
    """Map a known set of categories to hex colours, in sorted order, without collisions."""
    sorted_ids = sorted(category_ids)
    colors = sns.color_palette(palette=palette, n_colors=len(sorted_ids))
    return dict(zip(sorted_ids, [mpl.colors.rgb2hex(c) for c in colors]))


# Copied from lambosaur/pylbsr commit c378810, src/pylbsr/plotting.py::adjust_lightness
# (MIT, Lambert Moyon).
def adjust_lightness(hex_color: str, lightness: float) -> str:
    """Return ``hex_color`` with its HLS lightness set to ``lightness`` (0 black, 1 white)."""
    r, g, b = mpl.colors.to_rgb(hex_color)
    h, _l, s = colorsys.rgb_to_hls(r, g, b)
    return mpl.colors.to_hex(colorsys.hls_to_rgb(h, lightness, s))


def label(model: str, checkpoint: str | None = None) -> str:
    """Readable name of a model and checkpoint, e.g. 'RNA-FM (untrained twin)'."""
    name = MODEL_LABELS.get(model, model)
    if checkpoint is not None and checkpoint.startswith(data.RANDOM):
        return f"{name} (untrained twin)"
    return name


def rho_text(x: Sequence[float], y: Sequence[float]) -> str:
    """Spearman correlation as short text for a plot title."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r, p = stats.spearmanr(x[ok], y[ok])
    return f"rho = {r:.2f}, p = {p:.1g}, n = {ok.sum():,}"


# ----------------------------------------------------------------------------
# Report tables and selections
# ----------------------------------------------------------------------------


def report(name: str) -> pd.DataFrame:
    """Read a table under ``reports/``, e.g. ``report('maps/summary.tsv')``."""
    return pd.read_csv(config.path("reports") / name, sep="\t")


def selection(model: str, checkpoint: str) -> dict:
    """The VL1 selection of one model and checkpoint (best head, thresholds, regressions)."""
    path = config.path("reports") / "maps" / "selection" / model / f"{checkpoint}.json"
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------
# Base pairs
# ----------------------------------------------------------------------------


def gold(dataset: str) -> dict:
    """Gold base pairs keyed by sequence id: ``{id: (pairs (m, 2), resolved (L,))}``."""
    bp = data.basepairs(dataset)
    return {i: (p, r) for i, p, r in zip(bp["id"], bp["pairs"], bp["resolved"])}


def candidate_mask(length: int, resolved: np.ndarray | None = None, min_sep: int = 4) -> np.ndarray:
    """Pairs (i, j) that the evaluation scores: i < j, j - i >= min_sep, both resolved."""
    i, j = np.indices((length, length))
    mask = (j - i) >= min_sep
    if resolved is not None:
        r = np.asarray(resolved, bool)
        mask &= r[:, None] & r[None, :]
    return mask


def scored_pairs(
    pairs: np.ndarray, resolved: np.ndarray | None = None, min_sep: int = 4
) -> np.ndarray:
    """The gold pairs that the evaluation scores (same rule as ``candidate_mask``)."""
    pairs = np.asarray(pairs).reshape(-1, 2)
    keep = (pairs[:, 1] - pairs[:, 0]) >= min_sep
    if resolved is not None:
        r = np.asarray(resolved, bool)
        keep &= r[pairs[:, 0]] & r[pairs[:, 1]]
    return pairs[keep]


def paired_labels(length: int, pairs: np.ndarray) -> np.ndarray:
    """1 for a nucleotide in at least one gold pair, else 0."""
    y = np.zeros(length, dtype=int)
    if len(pairs):
        y[np.asarray(pairs).ravel()] = 1
    return y


# Adapted from lambosaur/pylbsr PR #8, commit 3660454, src/pylbsr/bio/rna_plot/layout.py::pair_table
# and pair_list (MIT, Lambert Moyon).
def pair_list(structure: str) -> np.ndarray:
    """0-based pairs (i < j) of a nested dot-bracket string, as an (m, 2) array."""
    stack, out = [], []
    for k, ch in enumerate(structure):
        if ch == "(":
            stack.append(k)
        elif ch == ")":
            if not stack:
                raise ValueError(f"unbalanced ')' at position {k}")
            out.append((stack.pop(), k))
        elif ch != ".":
            raise ValueError(f"unsupported character {ch!r} at position {k}")
    if stack:
        raise ValueError(f"unbalanced '(' at position {stack[-1]}")
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def split_pairs(pairs: np.ndarray) -> dict:
    """Split pairs into a drawable nested set and the rest.

    Returns a dict of (m, 2) arrays:

    * ``nested``: every nucleotide in at most one pair and no crossing pairs;
    * ``pseudoknot``: pairs that cross the nested set (each nucleotide still in one pair);
    * ``multiplet``: extra pairs of nucleotides that already have a partner.

    A pair with a stacked neighbour pair ((i+1, j-1) or (i-1, j+1)) wins over a lone pair
    when a nucleotide has two partners. Crossing pairs are removed one by one, always the
    pair with the most crossings, until the rest is nested.
    """
    pairs = [tuple(map(int, p)) for p in np.asarray(pairs).reshape(-1, 2)]
    pairset = set(pairs)

    def stacked(p: tuple[int, int]) -> int:
        i, j = p
        return ((i + 1, j - 1) in pairset) + ((i - 1, j + 1) in pairset)

    used, single, multiplet = set(), [], []
    for p in sorted(pairs, key=lambda p: (-stacked(p), p)):
        if p[0] in used or p[1] in used:
            multiplet.append(p)
        else:
            single.append(p)
            used.update(p)
    single = sorted(single)
    knot = []
    if single:
        a = np.array(single)
        i, j = a[:, 0], a[:, 1]
        c = (i[:, None] < i[None, :]) & (i[None, :] < j[:, None]) & (j[:, None] < j[None, :])
        cross = (c | c.T).astype(int)
        alive = np.ones(len(a), bool)
        tie = np.array([stacked(p) for p in single]) / 10.0  # prefer to keep stacked pairs
        while True:
            counts = cross[:, alive].sum(axis=1) * alive
            if counts.max() == 0:
                break
            worst = int(np.argmax(np.where(alive, counts - tie, -np.inf)))
            alive[worst] = False
        knot = [p for p, keep in zip(single, alive) if not keep]
        single = [p for p, keep in zip(single, alive) if keep]
    nested = single

    def arr(x: Iterable) -> np.ndarray:
        return np.array(sorted(x), dtype=int).reshape(-1, 2)

    return {"nested": arr(nested), "pseudoknot": arr(knot), "multiplet": arr(multiplet)}


def nested_dot_bracket(length: int, nested: np.ndarray) -> str:
    """Dot-bracket string of a nested pair set (one partner per nucleotide)."""
    s = ["."] * length
    for i, j in np.asarray(nested).reshape(-1, 2):
        s[i], s[j] = "(", ")"
    return "".join(s)


def pair_kind(seq: str, i: int, j: int) -> str:
    """'Watson-Crick', 'G-U wobble' or 'non-canonical' from the two letters."""
    pair = (seq[i] + seq[j]).upper().replace("T", "U")
    if pair in WATSON_CRICK:
        return "Watson-Crick"
    if pair in CANONICAL:
        return "G-U wobble"
    return "non-canonical"


def structure_summary(
    seq: str, pairs: np.ndarray, resolved: np.ndarray | None = None, min_sep: int = 4
) -> dict:
    """Counts that describe one gold structure (used in the data tour tables)."""
    L = len(seq)
    pairs = np.asarray(pairs).reshape(-1, 2)
    parts = split_pairs(pairs)
    kinds = pd.Series([pair_kind(seq, i, j) for i, j in pairs], dtype=object).value_counts()
    resolved = np.ones(L, bool) if resolved is None else np.asarray(resolved, bool)
    in_pairs = np.bincount(pairs.ravel(), minlength=L) if len(pairs) else np.zeros(L, int)
    short = int(((pairs[:, 1] - pairs[:, 0]) < min_sep).sum()) if len(pairs) else 0
    return {
        "length": L,
        "gc": (seq.upper().count("G") + seq.upper().count("C")) / L,
        "n_pairs": len(pairs),
        "pairs_per_nt": len(pairs) / L,
        "paired_fraction": float((in_pairs > 0)[resolved].mean()) if resolved.any() else np.nan,
        "watson_crick": int(kinds.get("Watson-Crick", 0)),
        "gu_wobble": int(kinds.get("G-U wobble", 0)),
        "non_canonical": int(kinds.get("non-canonical", 0)),
        "pseudoknot_pairs": len(parts["pseudoknot"]),
        "multiplet_nt": int((in_pairs > 1).sum()),
        "unresolved_nt": int((~resolved).sum()),
        "short_range_pairs": short,
        "scored_pairs": len(scored_pairs(pairs, resolved, min_sep)),
    }


# ----------------------------------------------------------------------------
# Attention maps
# ----------------------------------------------------------------------------


def symmetrize(A: np.ndarray) -> np.ndarray:
    """(A + A^T) / 2: attention from i to j and from j to i count the same."""
    return (A + A.T) / 2


def apc(S: np.ndarray) -> np.ndarray:
    """Average product correction: S - rowsum x colsum / total (ESM ``apc``)."""
    a1 = S.sum(axis=1, keepdims=True)
    a2 = S.sum(axis=0, keepdims=True)
    return S - a1 * a2 / S.sum()


def unit_score(A: np.ndarray, sign: int = 1) -> np.ndarray:
    """Score map of one head or pair channel, as in the scoring protocol (sym, APC, sign)."""
    return sign * apc(symmetrize(np.asarray(A, dtype=np.float64)))


def predict_pairs(score: np.ndarray, threshold: float, mask: np.ndarray) -> np.ndarray:
    """Pairs (i < j) with a score above the threshold among the candidates."""
    return np.argwhere((score > threshold) & mask)


def compare_pairs(pred: np.ndarray, gold_pairs: np.ndarray) -> dict:
    """Agreement of predicted and gold pairs: found, extra, missed, precision, recall, F1."""
    P = {tuple(map(int, p)) for p in np.asarray(pred).reshape(-1, 2)}
    G = {tuple(map(int, p)) for p in np.asarray(gold_pairs).reshape(-1, 2)}
    tp, fp, fn = P & G, P - G, G - P
    prec = len(tp) / len(P) if P else 0.0
    rec = len(tp) / len(G) if G else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    def arr(x: Iterable) -> np.ndarray:
        return np.array(sorted(x), dtype=int).reshape(-1, 2)

    return {
        "found": arr(tp),
        "extra": arr(fp),
        "missed": arr(fn),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def toy_attention(length: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A made-up attention map: two helices plus three 'hub' nucleotides that every row attends to.

    Returns (attention, gold pair matrix). The notebooks use it to explain APC.
    """
    rng = np.random.default_rng(seed)
    G = np.zeros((length, length))
    for i0, j0, n in [(2, 17, 5), (21, 37, 5)]:
        for t in range(n):
            G[i0 + t, j0 - t] = G[j0 - t, i0 + t] = 1
    hub = np.ones(length)
    hub[[0, 10, 30]] = 12
    A = 0.6 * hub[None, :] + 4 * G + 0.5 * rng.random((length, length))
    A = A / A.sum(axis=1, keepdims=True)
    return A, G.astype(bool)


# ----------------------------------------------------------------------------
# Drawings
# ----------------------------------------------------------------------------


def show_matrix(
    ax: Axes,
    M: np.ndarray,
    title: str,
    cmap: str = "viridis",
    gold_pairs: np.ndarray | None = None,
    q: float = 0.995,
) -> AxesImage:
    """Show an L x L map; optionally mark gold pairs (i < j) as red circles below the diagonal."""
    M = np.asarray(M, float)
    vmax = float(np.nanquantile(M, q))
    vmin = float(np.nanquantile(M, 1 - q)) if np.nanmin(M) < 0 else 0.0
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("white")  # NaN cells (e.g. a masked triangle) stay white
    im = ax.imshow(M, cmap=cm, vmin=vmin, vmax=max(vmax, vmin + 1e-12), interpolation="nearest")
    if gold_pairs is not None and len(gold_pairs):
        g = np.asarray(gold_pairs)
        ax.scatter(g[:, 0], g[:, 1], s=10, facecolors="none", edgecolors="red", linewidths=0.6)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    return im


def arc_diagram(
    ax: Axes,
    length: int,
    gold_pairs: np.ndarray,
    pred_pairs: np.ndarray | None = None,
    title: str = "",
) -> None:
    """Arcs above the line: gold pairs (found / missed). Arcs below: predicted pairs (found / extra)."""
    gold_pairs = np.asarray(gold_pairs).reshape(-1, 2)
    pred = np.empty((0, 2), int) if pred_pairs is None else np.asarray(pred_pairs).reshape(-1, 2)
    found = {tuple(map(int, p)) for p in compare_pairs(pred, gold_pairs)["found"]}

    def arcs(pairs: np.ndarray, up: bool, key_of: Callable[[int, int], str]) -> None:
        for i, j in pairs:
            w = j - i
            ax.add_patch(
                Arc(
                    ((i + j) / 2, 0),
                    w,
                    w,
                    theta1=0 if up else 180,
                    theta2=180 if up else 360,
                    color=AGREEMENT_COLORS[key_of((int(i), int(j)))],
                    lw=1.0,
                )
            )

    arcs(gold_pairs, True, lambda p: "found" if p in found else "missed")
    arcs(pred, False, lambda p: "found" if p in found else "extra")
    h = max([2] + [int(j - i) for i, j in np.vstack([gold_pairs, pred])]) / 2
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlim(-1, length)
    ax.set_ylim(-h * 1.05 if len(pred) else -2, h * 1.05)
    ax.set_yticks([])
    ax.set_xlabel("nucleotide position (gold pairs above the line, predicted pairs below)")
    ax.grid(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    agreement_legend(ax, loc="upper right")
    ax.set_title(title)


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Silence the NumPy-2 message that forgi's compiled extension prints at import."""
    with contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def layout(dotbracket: str) -> np.ndarray:
    """2D coordinates (L, 2) of a nested structure, ViennaRNA naview layout (forgi uses the same)."""
    import RNA

    old = RNA.cvar.rna_plot_type
    RNA.cvar.rna_plot_type = 1
    try:
        xy = RNA.get_xy_coordinates(dotbracket)
        return np.array([(xy.get(i).X, xy.get(i).Y) for i in range(len(dotbracket))])
    finally:
        RNA.cvar.rna_plot_type = old


def draw_gold_forgi(ax: Axes, seq: str, nested: np.ndarray, lighten: float = 0.0) -> np.ndarray:
    """Draw a nested structure with forgi: stems green, hairpins blue, multiloops red, ends orange.

    Returns the nucleotide coordinates. Falls back to ``draw_layout`` if forgi fails.
    """
    db = nested_dot_bracket(len(seq), nested)
    try:
        with _quiet():
            import forgi.graph.bulge_graph as fgb
            import forgi.visual.mplotlib as fvm

            bg = fgb.BulgeGraph.from_dotbracket(db, seq.upper().replace("T", "U"))
            _, coords = fvm.plot_rna(
                bg, ax=ax, text_kwargs={"fontsize": 4}, annotations=None, lighten=lighten
            )
        ax.set_aspect("equal")
        return np.asarray(coords)
    except Exception as err:  # noqa: BLE001 - forgi missing or failing: ViennaRNA layout instead
        log.warning("forgi drawing failed (%s); using the ViennaRNA layout", err)
        coords = layout(db)
        draw_layout(ax, coords, seq, nested)
        return coords


def draw_layout(
    ax: Axes,
    coords: np.ndarray,
    seq: str | None = None,
    pairs: np.ndarray | None = None,
    values: np.ndarray | None = None,
    cmap: Colormap | str = RNAFOLD_CMAP,
    vmin: float = 0,
    vmax: float = 1,
    size: float = 30,
    edge: Sequence[str] | None = None,
) -> PathCollection:
    """Own drawing on given coordinates: backbone, pair lines and coloured nucleotides.

    ``values`` (L,) colours the nucleotides (NaN = grey); returns the scatter for a colour bar.
    ``edge`` (L,) of colours draws a ring around each nucleotide (e.g. the true label).
    """
    coords = np.asarray(coords)
    ax.plot(coords[:, 0], coords[:, 1], color="#999999", lw=0.8, zorder=1)
    if pairs is not None:
        for i, j in np.asarray(pairs).reshape(-1, 2):
            ax.plot(coords[[i, j], 0], coords[[i, j], 1], color="#555555", lw=0.8, zorder=1)
    sc = None
    if values is None:
        ax.scatter(coords[:, 0], coords[:, 1], s=size, color="white", edgecolors="#555555", zorder=2)
    else:
        v = np.asarray(values, float)
        nan = ~np.isfinite(v)
        ax.scatter(
            coords[nan, 0], coords[nan, 1], s=size, color="#dddddd", edgecolors="#aaaaaa", zorder=2
        )
        ec = "none" if edge is None else list(np.asarray(edge, dtype=object)[~nan])
        sc = ax.scatter(
            coords[~nan, 0],
            coords[~nan, 1],
            s=size,
            c=v[~nan],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors=ec,
            linewidths=1.3,
            zorder=3,
        )
    if seq is not None:
        for (x, y), ch in zip(coords, seq):
            ax.text(x, y, ch, ha="center", va="center", fontsize=4, zorder=4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return sc


def overlay_pairs(
    ax: Axes,
    coords: np.ndarray,
    pairs: np.ndarray,
    color: str,
    ls: str = "-",
    lw: float = 1.6,
    zorder: int = 5,
) -> None:
    """Draw extra pair lines (predicted or pseudoknot pairs) on a structure drawing."""
    coords = np.asarray(coords)
    for i, j in np.asarray(pairs).reshape(-1, 2):
        ax.plot(
            coords[[i, j], 0], coords[[i, j], 1], ls=ls, color=color, lw=lw, alpha=0.85, zorder=zorder
        )


def agreement_legend(ax: Axes, extra: dict | None = None, loc: str = "lower left") -> None:
    """Legend for the agreement colours, plus optional entries ``name -> Line2D keyword dict``."""
    handles = [mpl.lines.Line2D([], [], color=c, lw=2, label=k) for k, c in AGREEMENT_COLORS.items()]
    for name, kw in (extra or {}).items():
        handles.append(mpl.lines.Line2D([], [], label=name, **kw))
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=8)


# Adapted from lambosaur/pylbsr PR #8, commit 3660454,
# src/pylbsr/bio/rna_plot/colors.py::probability_colorbar (MIT, Lambert Moyon).
def probability_colorbar(
    fig: Figure,
    ax: Axes | list[Axes],
    label_text: str,
    cmap: Colormap | str = RNAFOLD_CMAP,
) -> Colorbar:
    """Compact horizontal colour bar (0 to 1) under ``ax``."""
    cb = fig.colorbar(
        ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=cmap),
        ax=ax,
        orientation="horizontal",
        fraction=0.04,
        pad=0.02,
        aspect=30,
        shrink=0.6,
    )
    cb.set_label(label_text, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return cb


# ----------------------------------------------------------------------------
# Small probes
# ----------------------------------------------------------------------------

KMER_SYMBOLS = "ACGU"


def kmer_window(seq: str, k: int) -> np.ndarray:
    """One-hot features of positions i-k .. i+k (A, C, G, U, other, padding) for every i."""
    s = seq.upper().replace("T", "U")
    code = np.array([KMER_SYMBOLS.index(ch) if ch in KMER_SYMBOLS else 4 for ch in s])
    padded = np.concatenate([np.full(k, 5), code, np.full(k, 5)])
    L = len(s)
    eye = np.eye(6, dtype=np.float32)
    return np.concatenate([eye[padded[o : o + L]] for o in range(2 * k + 1)], axis=1)


def fit_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    Cs: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    n_splits: int = 3,
) -> tuple[Pipeline, pd.DataFrame]:
    """L2 logistic regression; C is chosen by grouped inner cross-validation on training data.

    Groups are sequences, so no RNA is in the inner training part and the inner test part
    at the same time. The score is the average precision (AUPRC).
    Returns (fitted pipeline, table of inner-CV scores per C).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = []
    for C in Cs:
        scores = []
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
            m.fit(X[tr], y[tr])
            scores.append(average_precision_score(y[te], m.predict_proba(X[te])[:, 1]))
        rows.append({"C": C, "inner_cv_auprc": float(np.mean(scores))})
    table = pd.DataFrame(rows)
    best = float(table.loc[table.inner_cv_auprc.idxmax(), "C"])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=3000)).fit(X, y)
    return model, table


# ----------------------------------------------------------------------------
# Evaluation plots
# ----------------------------------------------------------------------------


# Adapted from lambosaur/pylbsr commit c378810, src/pylbsr/ml_stats/roc_prc.py::PRCresults.plot
# (MIT, Lambert Moyon): curve plus the random-classifier line at the class prevalence.
def plot_prc(
    ax: Axes, y_true: np.ndarray, y_score: np.ndarray, label_text: str, **plot_kw: object
) -> float:
    """Draw one precision-recall curve; return its average precision (AUPRC)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve

    prec, rec, _ = precision_recall_curve(y_true, y_score)
    ap = float(average_precision_score(y_true, y_score))
    ax.plot(rec, prec, label=f"{label_text} (AUPRC {ap:.3f})", **plot_kw)
    ax.axhline(np.mean(y_true), linestyle="--", color="#888888", lw=1)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    return ap


# Adapted from lambosaur/pylbsr commit c378810,
# src/pylbsr/ml_stats/roc_prc.py::plot_predproba_distributions (MIT, Lambert Moyon): one run.
def plot_score_densities(
    ax: Axes,
    y_true: np.ndarray,
    y_score: np.ndarray,
    class_names: tuple[str, str] = ("unpaired", "paired"),
    colors: tuple[str, str] = ("#43b0d0", "#cf385b"),
) -> None:
    """Density of predicted probabilities, split by the true class."""
    y_true = np.asarray(y_true)
    for cls, name, color in zip((0, 1), class_names, colors):
        sns.kdeplot(
            np.asarray(y_score)[y_true == cls],
            fill=True,
            alpha=0.3,
            color=color,
            cut=0,
            ax=ax,
            label=f"{name} (n = {(y_true == cls).sum():,})",
        )
    ax.set_xlim(0, 1)
    ax.set_xlabel("predicted probability of 'paired'")
    ax.set_ylabel("density")
    ax.legend(frameon=False)


# Adapted from lambosaur/pylbsr commit c378810, src/pylbsr/ml_stats/pca.py::plot_samples_pca_2d
# (MIT, Lambert Moyon): takes precomputed PC coordinates and supports a continuous colour.
def plot_pca_2d(
    ax: Axes,
    pcs: np.ndarray,
    explained: np.ndarray,
    labels: Sequence | None = None,
    colors_labels: dict | None = None,
    values: np.ndarray | None = None,
    cmap: str = "viridis",
    title: str = "",
    s: float = 8,
    cbar_label: str = "",
) -> None:
    """Scatter of samples on PC1 and PC2, coloured by a label or by a continuous value."""
    if values is not None:
        sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=values, cmap=cmap, s=s, alpha=0.7, edgecolor="none")
        plt.colorbar(sc, ax=ax, shrink=0.8, label=cbar_label)
    else:
        labels = np.asarray(labels)
        if not colors_labels:
            colors_labels = make_categorical_palette(set(labels))
        for name in sorted(set(labels)):
            m = labels == name
            ax.scatter(
                pcs[m, 0],
                pcs[m, 1],
                color=colors_labels[name],
                s=s,
                alpha=0.7,
                edgecolor="white",
                linewidths=0.2,
                label=f"{name} ({m.sum():,})",
            )
    ax.set_xlabel(f"PC1 ({100 * explained[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100 * explained[1]:.1f}% variance)")
    ax.set_title(title)
