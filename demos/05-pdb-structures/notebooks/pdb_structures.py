# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Demo 05 · PDB structures: do models see base pairs?
#
# This demo asks whether RNA language models store base pairs, and in which part of the model.
# It compares attention maps and a per-nucleotide probe with the true structures of RNAs solved in 3D.
# Every result stands next to an untrained twin and a baseline that needs no model.
#
# Run time: about 1 minute on a laptop CPU.

# %% [markdown]
# ## Why this demo
#
# An RNA molecule folds back on itself.
# Two nucleotides that bind each other form a **base pair**, and the list of all base pairs is the **secondary structure**.
# Attention maps of transformer models can look like base-pair matrices, so it is tempting to read the structure from them.
# Three traps make that reading unreliable:
#
# - A few "hub" nucleotides dominate raw attention maps and hide the pairs until we correct the map.
# - A model has hundreds of heads, and the best head on the test split is high partly by chance.
# - Local sequence alone (G and C pair more often, loops have typical motifs) already predicts much of the paired state.
#
# We therefore correct the maps, choose heads and thresholds on a validation split, and compare every trained model with its untrained twin and with a model-free baseline.
#
# Terms new in this demo (demo 01 explains embedding, layer, probe, untrained twin and k-mer control):
#
# - **Attention map**: for every nucleotide, the weights with which one head of a transformer "looks at" each other nucleotide.
#   For a sequence of length L, it is an L x L table.
# - **Head**: one of the parallel attention units of a layer.
#   Each head gives its own attention map.
# - **APC** (average product correction): removes the part of a map that the row and column totals alone explain.
# - **F1**: the harmonic mean of precision (the fraction of predicted pairs that are true) and recall (the fraction of true pairs that are predicted).
# - **AUPRC**: the area under the precision-recall curve.
#   A random guess scores the prevalence, the fraction of positives.
# - **k-mer window**: the letters at positions i-k to i+k around one nucleotide, one-hot coded.
#   It measures what the local sequence alone explains.
# - **RNAfold**: a physics-based folding program (ViennaRNA) with no training on these data.
#
# Questions:
#
# 1. Does one attention head point from each nucleotide to its base-pair partner?
# 2. Which parts of the structure does that head find, and which does it miss?
# 3. Can a simple probe read the paired state of one nucleotide from its embedding?
# 4. Do properties of the chains, such as length, move the scores as well as the model does?

# %% [markdown]
# ## Setup

# %% [markdown]
# ### Imports

# %%
import logging
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.metrics import average_precision_score

from wp3demo import config, data, structure as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)
T0 = time.time()

# %% [markdown]
# ### Parameters
#
# Change these values to repeat the analysis with another model, layer or RNA.
# Model names are folder names under `precomputed/` (`rnafm`, `structrfm`, `utrlm`, `ribonanzanet`, `efold`).

# %%
MODEL = "rnafm"  # model for the probe section
LAYER = None  # None: use the layer that the training-side cross-validation chose (reports/position)
HEAD = None  # None: use the head chosen on VL1 (reports/maps/selection); else (layer_index, head_index) for MODEL
MAP_MODELS = ["ribonanzanet", "structrfm", "rnafm"]  # trained models for the attention figures
TWIN_OF = "rnafm"  # the untrained twin of this model is shown next to the trained models
EXAMPLES = {"tRNA (6N1D chain BATN)": "6N1D_BATN", "preQ1-II riboswitch (4JF2 chain A)": "4JF2_A"}
KMER_K = 2  # half-width of the k-mer window baseline (window = 2k + 1 nucleotides)
MIN_SEP = 4  # pairs with j - i < MIN_SEP are not scored (same rule as the reports)
# True: also save the figures as PNG files in the folder "figures" of config.toml
SAVE_FIGURES = False

# %% [markdown]
# ### Initialization

# %%
st.setup_style()
FIG_DIR = config.path("figures") / "05-pdb-structures"
if SAVE_FIGURES:
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure to FIG_DIR if SAVE_FIGURES is True."""
    if SAVE_FIGURES:
        fig.savefig(FIG_DIR / f"{name}.png")


TRAINED = {m: data.trained(m) for m in MAP_MODELS + [MODEL, TWIN_OF]}
MAP_RUNS = [(m, TRAINED[m]) for m in MAP_MODELS] + [(TWIN_OF, data.RANDOM)]
print(config.summary())
print("map runs:", MAP_RUNS)

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# The **PDB** (Protein Data Bank) stores 3D structures of molecules, solved by X-ray crystallography, NMR or cryo-electron microscopy.
# The benchmark of Wang et al. (2026) took RNA chains from the PDB and computed their base pairs from the 3D atom positions.
# This gold standard differs from structures inferred by sequence comparison (demo 06) in three ways:
#
# - It includes **non-canonical pairs**.
#   Canonical pairs are A-U, G-C (Watson-Crick) and G-U (wobble).
#   Every other combination is non-canonical.
# - It includes **multiplets**: one nucleotide can pair with two or more partners in 3D.
# - Some nucleotides are **unresolved**: the experiment did not see them, so we do not know their pairs.
#   The evaluation masks them.
#
# The set has three parts, and no chain is in both VL1 and TS:
#
# - **VL1** (40 chains) is the validation split: we choose heads, layers and thresholds on it.
# - **TS** (70 chains) is the test split: we only report results on it.
# - **TS-Hard** (15 of the 70 TS chains) are the chains that the source study marks as hard (no close homologue in its training data).
#
# Known issue: the training data of eFold and RibonanzaNet can overlap the PDB structures.
# We have not checked this, so read their scores here as possibly optimistic.

# %%
splits = {}
for split in ["vl1", "ts"]:
    cov = data.covariates("wang2026", "pdb_ss", split)
    seqs = data.sequences("wang2026", "pdb_ss", split)
    splits[split] = cov.merge(seqs, on="id")
GOLD = st.gold("pdb_ss")

rows = []
for split, df in splits.items():
    for _, r in df.iterrows():
        pairs, resolved = GOLD[r.id]
        s = st.structure_summary(r.sequence, pairs, resolved, MIN_SEP)
        s.update(id=r.id, split=split.upper(), pdb_chain=r.pdb_chain, ts_hard=bool(r.ts_hard))
        rows.append(s)
pdb = pd.DataFrame(rows)
pdb["group"] = np.where(pdb.ts_hard, "TS-Hard", pdb.split)
pdb["unresolved_fraction"] = pdb.unresolved_nt / pdb.length

COUNT_COLS = [
    "n_pairs",
    "watson_crick",
    "gu_wobble",
    "non_canonical",
    "pseudoknot_pairs",
    "multiplet_nt",
    "unresolved_nt",
    "short_range_pairs",
]


def describe(d: pd.DataFrame) -> dict:
    out = {
        "chains": len(d),
        "length_median": d.length.median(),
        "length_min": d.length.min(),
        "length_max": d.length.max(),
        "gc_mean": round(d.gc.mean(), 3),
    }
    out.update({c: int(d[c].sum()) for c in COUNT_COLS})
    return out


table = pd.DataFrame(
    {
        "VL1": describe(pdb[pdb.split == "VL1"]),
        "TS": describe(pdb[pdb.split == "TS"]),
        "TS-Hard": describe(pdb[pdb.ts_hard]),
    }
).T
display(table)  # noqa: F821

# %% [markdown]
# How to read the table:
#
# - `n_pairs` is split into `watson_crick`, `gu_wobble` and `non_canonical` pairs.
# - `pseudoknot_pairs` are pairs that cross other pairs.
#   A drawing on paper cannot show them without crossing lines.
# - `multiplet_nt` counts nucleotides with more than one partner.
# - `short_range_pairs` have fewer than 4 nucleotides between the two partners.
#   A real hairpin loop needs at least 3 unpaired nucleotides, so the evaluation drops them.

# %% [markdown]
# ### Quality checks (QC)
#
# The chains differ in length, GC content, pair density and the fraction of unresolved nucleotides.
# Each of these properties can move a score without any change in the model, so we look at them before we interpret anything.
# Compare the three groups: a property that differs between VL1 and TS can change how well a choice made on VL1 carries over to TS.
# Section 4 comes back to these properties with the per-chain scores.

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
order = ["VL1", "TS", "TS-Hard"]
colors = dict(zip(order, ["#66c2a5", "#fc8d62", "#8da0cb"]))
for ax, col, xlabel in zip(
    axes,
    ["length", "gc", "pairs_per_nt", "unresolved_fraction"],
    ["length (nt)", "GC fraction", "base pairs per nucleotide", "unresolved fraction"],
):
    for g in order:
        sub = pdb[pdb.ts_hard] if g == "TS-Hard" else pdb[pdb.split == g]
        ax.hist(sub[col], bins=20, alpha=0.5, color=colors[g], label=f"{g} (n = {len(sub):,})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("chains")
axes[0].legend(frameon=False)
axes[0].set_title("Length: most chains are shorter than 150 nt")
axes[1].set_title("GC fraction per chain")
axes[2].set_title("Pair density: pairs per nucleotide")
axes[3].set_title("Unresolved nucleotides (not seen in 3D)")
fig.suptitle("PDB set: VL1 (validation), TS (test), TS-Hard (hard subset of TS)", y=1.04)
save(fig, "data_distributions")
plt.show()

# %% [markdown]
# ### Load the data with `wp3demo.data`
#
# Four functions of `wp3demo.data` give everything that this notebook reads.
# Rows are always in the order of the subset id files.

# %%
nuc = data.nucleotide(MODEL, TRAINED[MODEL], "wang2026", "pdb_ss", "vl1")
print(
    "per-nucleotide embeddings X:", nuc["X"].shape, "= (all nucleotides of VL1, layers, dimensions)"
)
print("layers:", nuc["layer"])
print("sequence 0 is X[offset[0]:offset[1]], offset[:3] =", nuc["offset"][:3])

bp = data.basepairs("pdb_ss")
print("gold base pairs of the first chain (0-based, i < j):", bp["pairs"][0][:5].tolist(), "...")

maps = data.Maps(MODEL, TRAINED[MODEL], "pdb_ss", "ts", "attention")
A = maps.get(0)
print("attention of TS chain 0:", A.shape, "= (L, L, layers, heads)")

L0 = int(splits["ts"].length.iloc[0])
print("dot-bracket of TS chain 0:", data.dot_bracket(L0, GOLD[splits["ts"].id.iloc[0]][0]))
del nuc

# %% [markdown]
# ### The two example RNAs
#
# We follow two RNAs of the test split (TS) through the whole notebook.
# A **tRNA** has the well-known cloverleaf structure.
# The **preQ1-II riboswitch** binds a small molecule and contains a pseudoknot.

# %%
ts = splits["ts"].reset_index(drop=True)
EX = {}
for name, chain in EXAMPLES.items():
    k = int(np.flatnonzero(ts.pdb_chain == chain)[0])
    rid, seq = ts.id[k], ts.sequence[k]
    pairs, resolved = GOLD[rid]
    EX[name] = {
        "k": k,
        "id": rid,
        "seq": seq,
        "L": len(seq),
        "pairs": pairs,
        "resolved": resolved,
        "parts": st.split_pairs(pairs),
    }
    s = st.structure_summary(seq, pairs, resolved, MIN_SEP)
    print(
        f"{name}: TS index {k}, {len(seq)} nt, {s['n_pairs']} pairs "
        f"({s['non_canonical']} non-canonical, {s['pseudoknot_pairs']} pseudoknot, "
        f"{s['multiplet_nt']} multiplet nt, {s['unresolved_nt']} unresolved nt)"
    )
    print("  ", seq)
    print("  ", data.dot_bracket(len(seq), pairs))

# %% [markdown]
# ## Analysis

# %% [markdown]
# ### 1. Attention maps: does one head point at the base-pair partner?
#
# **Why.** A head that tracks base pairs has high attention at the gold pairs, so its map can look like a structure.
# Raw maps have two problems that hide this signal:
#
# 1. They are not symmetric: i can look at j more than j looks at i.
#    A base pair has no direction, so we average the map with its transpose: S = (A + A^T) / 2.
# 2. Some nucleotides collect attention from every other nucleotide.
#    These "hub" nucleotides make bright full columns that hide the pairs.
#    APC subtracts, from every cell (i, j), the value that the row total of i and the column total of j alone predict:
#    S_apc(i, j) = S(i, j) - row_i x col_j / total.
#    What is left is the part that is specific to the pair (i, j).
#
# **How.** Each layer has several heads, and each head gives one L x L map.
# We symmetrise each map, apply APC, and call a pair (i, j) predicted if its value is above a threshold.
# On VL1 only, we choose the head and the threshold, and we apply both unchanged to TS.
#
# The small example below uses a made-up map with two helices and three hub nucleotides.

# %%
A_toy, G_toy = st.toy_attention()
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
st.show_matrix(axes[0], G_toy, "gold base pairs (two helices)", cmap="Greys")
st.show_matrix(axes[1], A_toy, "raw attention: hub columns dominate")
st.show_matrix(axes[2], st.symmetrize(A_toy), "symmetrised: hubs make rows and columns")
st.show_matrix(
    axes[3], st.apc(st.symmetrize(A_toy)), "after APC: the helices stand out", cmap="RdBu_r"
)
fig.suptitle(
    "Toy example: why we symmetrise and apply APC before we compare a map with base pairs", y=1.04
)
save(fig, "apc_toy")
plt.show()

# %% [markdown]
# **How the head is chosen.**
# For every head we tried many thresholds on the APC map.
# On VL1 only, we kept the head and threshold with the best mean F1 per chain.
# The selections are stored in `precomputed_results/reports/maps/selection/<model>/<checkpoint>.json`.
# The next cell applies the selected head of each model to the two example RNAs.


# %%
def map_unit(model: str, checkpoint: str) -> tuple[int, int, float, str]:
    """Selected head of a model and checkpoint: (layer_index, head_index, VL1 threshold, label)."""
    sel = st.selection(model, checkpoint)
    if HEAD is not None and model == MODEL and not checkpoint.startswith(data.RANDOM):
        li, hi = HEAD
        thr = sel["attn_thr_apc"][li][hi]
    else:
        li, hi, thr = (
            sel["best_attn"]["layer_index"],
            sel["best_attn"]["head_index"],
            sel["best_attn"]["threshold_apc"],
        )
    return li, hi, thr, f"layer {li + 1}, head {hi}"


MAPS = {(m, c): data.Maps(m, c, "pdb_ss", "ts", "attention") for m, c in MAP_RUNS}
per_seq = st.report("maps/pdb_best_per_sequence.tsv")

pred_store = {}
check = []
for name, ex in EX.items():
    mask = st.candidate_mask(ex["L"], ex["resolved"], MIN_SEP)
    gold_scored = st.scored_pairs(ex["pairs"], ex["resolved"], MIN_SEP)
    for m, c in MAP_RUNS:
        li, hi, thr, unit = map_unit(m, c)
        A = MAPS[(m, c)].get(ex["k"])[:, :, li, hi]
        score = st.unit_score(A)
        pred = st.predict_pairs(score, thr, mask)
        cmp = st.compare_pairs(pred, gold_scored)
        pred_store[(name, m, c)] = {"A": A, "score": score, "pred": pred, "cmp": cmp, "unit": unit}
        ref = per_seq[
            (per_seq.model == m)
            & (per_seq.checkpoint_tag == c)
            & (per_seq.kind == "best_attn")
            & (per_seq.id == ex["id"])
        ]
        check.append(
            {
                "rna": name,
                "model": st.label(m, c),
                "unit": unit,
                "f1_here": round(cmp["f1"], 3),
                "f1_report": round(float(ref.f1.iloc[0]), 3) if len(ref) and HEAD is None else np.nan,
            }
        )
pd.DataFrame(check)

# %% [markdown]
# The column `f1_here` is computed in this notebook.
# The column `f1_report` is the value in `precomputed_results/reports/maps/pdb_best_per_sequence.tsv`.
# When the two agree, this notebook follows the same protocol as the reports.

# %%
KIND_CMAP = ListedColormap(["white", "black", "#CC79A7", "#E69F00"])


def attention_panel(name: str) -> plt.Figure:
    ex = EX[name]
    n = len(MAP_RUNS)
    fig, axes = plt.subplots(2, n + 1, figsize=(3.4 * (n + 1), 7.6), layout="constrained")
    kinds = np.zeros((ex["L"], ex["L"]))
    for code, key in [(1, "nested"), (2, "pseudoknot"), (3, "multiplet")]:
        for i, j in ex["parts"][key]:
            kinds[i, j] = kinds[j, i] = code
    st.show_matrix(
        axes[0, 0], data.pair_matrix(ex["L"], ex["pairs"]), "gold base-pair matrix", cmap="Greys"
    )
    axes[1, 0].imshow(kinds, cmap=KIND_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axes[1, 0].set_title("pair kinds: nested (black),\npseudoknot (pink), multiplet (orange)")
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])
    axes[1, 0].grid(False)
    gold_scored = st.scored_pairs(ex["pairs"], ex["resolved"], MIN_SEP)
    for col, (m, c) in enumerate(MAP_RUNS, start=1):
        p = pred_store[(name, m, c)]
        st.show_matrix(axes[0, col], p["A"], f"{st.label(m, c)}\nraw attention, {p['unit']}")
        upper = np.where(np.triu(np.ones_like(p["score"], bool), 1), p["score"], np.nan)
        st.show_matrix(
            axes[1, col],
            upper,
            f"symmetrised + APC (upper triangle)\nTS F1 = {p['cmp']['f1']:.2f} at the VL1 threshold",
            cmap="magma",
            gold_pairs=gold_scored,
        )
    fig.suptitle(
        f"{name}, {ex['L']} nt: attention of the VL1-selected head against the gold pairs "
        "(red circles below the diagonal = gold pairs)"
    )
    return fig


for i, name in enumerate(EX):
    fig = attention_panel(name)
    save(fig, f"attention_vs_pairs_{i + 1}")
    plt.show()

# %% [markdown]
# **What to look for.**
#
# - A good head shows a bright anti-diagonal stripe for each helix: (i, j), (i+1, j-1), (i+2, j-2) and so on.
#   In the APC panel, the bright cells sit above the red circles.
# - The untrained twin shows no helix stripes.
#   Its raw map has vertical stripes from a few nucleotides, and after APC it looks like noise.
#   Any F1 above zero for the twin is chance agreement.
# - RibonanzaNet is a special case.
#   It was trained on chemical-mapping data, which report directly whether a nucleotide is paired, and a pair track biases its attention.
#   Its good maps are therefore not a pure language-model result.
#   Its training data can also overlap the PDB structures (not checked).

# %% [markdown]
# **All heads at once.**
# The heatmaps below show the VL1 F1 of every head and layer (from `precomputed_results/reports/maps/pdb_unit_scores.tsv`).
# The star marks the head that VL1 selected.
# The title also gives its TS F1, which played no part in the choice.

# %%
units = st.report("maps/pdb_unit_scores.tsv")
units = units[units.kind == "attn"]
fig, axes = plt.subplots(1, len(MAP_RUNS), figsize=(4.4 * len(MAP_RUNS), 4.8), layout="constrained")
vmax = units[units.model.isin(MAP_MODELS)].vl1_f1_mean.max()
for ax, (m, c) in zip(axes, MAP_RUNS):
    u = units[(units.model == m) & (units.checkpoint_tag == c)].copy()
    u["layer_number"] = u.layer.str.replace("body_", "").astype(int)
    u["unit"] = u.unit.astype(int)
    grid = u.pivot(index="layer_number", columns="unit", values="vl1_f1_mean").sort_index()
    im = ax.imshow(
        grid.values,
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=vmax,
        origin="lower",
        extent=(-0.5, grid.shape[1] - 0.5, 0.5, grid.shape[0] + 0.5),
    )
    best = u.loc[u.vl1_f1_mean.idxmax()]
    ax.scatter(best.unit, best.layer_number, marker="*", s=160, color="red", edgecolor="white")
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.grid(False)
    ax.set_title(
        f"{st.label(m, c)}\nstar: layer {best.layer_number}, head {best.unit}\n"
        f"VL1 F1 {best.vl1_f1_mean:.2f}, TS F1 {best.ts_f1_mean:.2f}"
    )
fig.colorbar(im, ax=axes, shrink=0.8, label="mean F1 per chain on VL1")
fig.suptitle(
    "Base-pair F1 of every attention head on VL1 (star = selected head): the signal sits in very few heads"
)
save(fig, "head_layer_f1")
plt.show()

# %% [markdown]
# **Pitfalls.**
#
# - Never choose the head on the test split.
#   With hundreds of heads, the best test head is high partly by chance.
# - The threshold also comes from VL1.
#   A threshold tuned on TS would inflate the TS numbers.
# - A high F1 of one head does not mean that the model "knows" the structure in general.
#   It shows that one map correlates with base pairs on these data.

# %% [markdown]
# ### 2. Structure drawings: which parts of the structure does the head find?
#
# **Why.** An F1 value says how many pairs a head finds, not which ones.
# A drawing shows whether the found pairs form whole helices, scattered single pairs or pairs shifted by one position.
#
# **How.** We draw the gold structure with the `forgi` library.
# forgi colours the structure elements: stems (helices) green, hairpin loops blue, multiloops red, interior loops yellow and the free ends orange.
# A drawing on paper needs a nested structure: each nucleotide has at most one partner and no two pairs cross.
# We therefore draw the nested part and add the pseudoknot pairs as dashed pink lines.
# On the same layout we draw the pairs that the selected head predicts on TS: green = found (predicted and in the gold standard), orange = extra (predicted, not in the gold standard), blue = missed (in the gold standard, not predicted).


# %%
def structure_panel(name: str) -> plt.Figure:
    ex = EX[name]
    n = len(MAP_RUNS)
    fig, axes = plt.subplots(1, n + 1, figsize=(4.2 * (n + 1), 4.8))
    coords = st.draw_gold_forgi(axes[0], ex["seq"], ex["parts"]["nested"])
    st.overlay_pairs(
        axes[0], coords, ex["parts"]["pseudoknot"], st.PSEUDOKNOT_STYLE["color"], ls="--", lw=1.4
    )
    axes[0].set_title(
        f"gold structure (forgi)\n{len(ex['parts']['nested'])} nested pairs, "
        f"{len(ex['parts']['pseudoknot'])} pseudoknot pairs (dashed)"
    )
    gold_scored = st.scored_pairs(ex["pairs"], ex["resolved"], MIN_SEP)
    for ax, (m, c) in zip(axes[1:], MAP_RUNS):
        p = pred_store[(name, m, c)]
        st.draw_layout(ax, coords, None, None, size=8)
        for key in ["missed", "extra", "found"]:
            lw = 0.3 if len(p["cmp"][key]) > 60 else 1.6  # many lines: draw them thin
            st.overlay_pairs(ax, coords, p["cmp"][key], st.AGREEMENT_COLORS[key], lw=lw)
        cm = p["cmp"]
        ax.set_title(
            f"{st.label(m, c)}, {p['unit']}\n{len(cm['found'])} found, {len(cm['extra'])} extra, "
            f"{len(cm['missed'])} missed of {len(gold_scored)} (F1 {cm['f1']:.2f})"
        )
    st.agreement_legend(axes[1])
    fig.suptitle(f"{name}: gold structure and the pairs of the VL1-selected attention head", y=1.03)
    return fig


for i, name in enumerate(EX):
    fig = structure_panel(name)
    save(fig, f"structure_drawing_{i + 1}")
    plt.show()

# %% [markdown]
# **Arc diagrams** are a simple alternative.
# The sequence is a horizontal line, and each pair is an arc.
# Gold pairs are above the line and predicted pairs below it.
# Arc diagrams show pseudoknots and multiplets without any layout problem.

# %%
fig, axes = plt.subplots(len(EX), 1, figsize=(13, 3.6 * len(EX)))
m0, c0 = MAP_RUNS[0]
for ax, (name, ex) in zip(np.atleast_1d(axes), EX.items()):
    p = pred_store[(name, m0, c0)]
    st.arc_diagram(
        ax,
        ex["L"],
        st.scored_pairs(ex["pairs"], ex["resolved"], MIN_SEP),
        p["pred"],
        title=f"{name}: {st.label(m0, c0)}, {p['unit']} (F1 {p['cmp']['f1']:.2f})",
    )
fig.tight_layout()
save(fig, "arc_diagrams")
plt.show()

# %% [markdown]
# **What to look for.**
# Long helices are usually found first.
# Short helices, pseudoknots and non-canonical pairs are usually missed.
# Extra pairs often sit next to a true helix, shifted by one position.
#
# **Pitfalls.**
# F1 counts a shifted pair as wrong, so F1 is a strict score.
# A drawing with many orange pairs next to green helices is closer to the truth than its F1 suggests.

# %% [markdown]
# ### 3. A paired/unpaired probe: is pairing readable from one nucleotide?
#
# **Why.** An attention map shows one head at a time.
# The embedding of a nucleotide is the full output of a layer, so a probe tests the information of the whole layer at once.
# Local sequence alone already predicts part of the paired state, so the probe needs a baseline without a model.
#
# **How.** The probe is a logistic regression on the per-nucleotide embedding of one layer.
# It multiplies each number by a weight, adds the results and converts the sum into a probability of "paired".
# If such a simple model works, the paired state is linearly readable from that layer.
# We fit the probe on VL1 (all resolved nucleotides) and test it on TS.
# The regularisation strength C comes from 3-fold cross-validation inside VL1, with whole chains kept together.
# The layer comes from the training-side cross-validation of the reports, never from TS.
# We fit the same probe on the untrained twin and on a k-mer window.

# %%
pos_summary = st.report("position/summary_position.tsv")


def chosen_layer(model: str, checkpoint: str) -> str:
    r = pos_summary[
        (pos_summary.model == model)
        & (pos_summary.checkpoint == checkpoint)
        & (pos_summary.family == "nucleotide")
        & (pos_summary.scheme == "pdb")
        & (pos_summary.test == "TS")
    ]
    return r.layer_cv.iloc[0]


layer = LAYER or chosen_layer(MODEL, TRAINED[MODEL])
print(
    f"probe layer for {st.label(MODEL)}: {layer} (chosen by training-side cross-validation, not on TS)"
)


def labels_of(ids: np.ndarray | pd.Series, lengths: np.ndarray | pd.Series) -> pd.DataFrame:
    rows = []
    for k, (rid, L) in enumerate(zip(ids, lengths)):
        pairs, resolved = GOLD[rid]
        rows.append(
            pd.DataFrame(
                {
                    "chain": k,
                    "pos": np.arange(L),
                    "y": st.paired_labels(L, pairs),
                    "resolved": resolved,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def nucleotide_xy(
    model: str, checkpoint: str, split: str, layer: str
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Embeddings and labels of all resolved nucleotides of a split."""
    nuc = data.nucleotide(model, checkpoint, "wang2026", "pdb_ss", split, layers=[layer])
    meta = labels_of(nuc["id"], np.diff(nuc["offset"]))
    keep = meta.resolved.to_numpy()
    return nuc["X"][:, 0][keep], meta[keep].reset_index(drop=True), nuc["id"]


def kmer_xy(split: str) -> tuple[np.ndarray, pd.DataFrame]:
    seqs = splits[split].reset_index(drop=True)
    X = np.concatenate([st.kmer_window(s, KMER_K) for s in seqs.sequence])
    meta = labels_of(seqs.id, seqs.sequence.str.len())
    keep = meta.resolved.to_numpy()
    return X[keep], meta[keep].reset_index(drop=True)


probe_runs = {}
for key, (m, c) in {"trained": (MODEL, TRAINED[MODEL]), "twin": (MODEL, data.RANDOM)}.items():
    Xtr, mtr, _ = nucleotide_xy(m, c, "vl1", layer)
    Xte, mte, ids_te = nucleotide_xy(m, c, "ts", layer)
    assert list(ids_te) == list(ts.id)
    model, cv = st.fit_probe(Xtr, mtr.y.to_numpy(), mtr.chain.to_numpy())
    probe_runs[key] = {
        "label": st.label(m, c),
        "p": model.predict_proba(Xte)[:, 1],
        "meta": mte,
        "cv": cv,
    }
Xtr, mtr = kmer_xy("vl1")
Xte, mte = kmer_xy("ts")
model, cv = st.fit_probe(Xtr, mtr.y.to_numpy(), mtr.chain.to_numpy())
probe_runs["kmer"] = {
    "label": f"k-mer window (k = {KMER_K})",
    "p": model.predict_proba(Xte)[:, 1],
    "meta": mte,
    "cv": cv,
}

res = pd.DataFrame(
    [
        {
            "probe input": r["label"],
            "chosen C": r["cv"].loc[r["cv"].inner_cv_auprc.idxmax(), "C"],
            "inner-CV AUPRC (VL1)": r["cv"].inner_cv_auprc.max(),
            "TS AUPRC": average_precision_score(r["meta"].y, r["p"]),
        }
        for r in probe_runs.values()
    ]
)
print(f"TS prevalence (fraction of paired nucleotides): {probe_runs['trained']['meta'].y.mean():.3f}")
res.round(3)

# %% [markdown]
# A probe that guesses at random gets an AUPRC equal to the prevalence, the fraction of paired nucleotides (about 0.72 here).
# The useful range is therefore 0.72 to 1, and small differences matter.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for r, color in zip(probe_runs.values(), ["#1b9e77", "#7570b3", "#999999"]):
    st.plot_prc(axes[0], r["meta"].y, r["p"], r["label"], color=color)
axes[0].legend(frameon=False, loc="lower left")
axes[0].set_title(f"TS precision-recall at {layer} (dashed = prevalence)")
st.plot_score_densities(axes[1], probe_runs["trained"]["meta"].y, probe_runs["trained"]["p"])
axes[1].set_title(f"{probe_runs['trained']['label']}: probe probabilities on TS by true class")
save(fig, "probe_prc")
plt.show()

# %% [markdown]
# Now we paint the probe probability on the structure drawings.
# Each circle is one nucleotide, and its colour is the probability of "paired" (purple = 0, red = 1).
# A black ring marks a nucleotide that is paired in the gold standard.
# Grey circles are unresolved nucleotides.


# %%
def probe_values(key: str, k: int, L: int) -> np.ndarray:
    r = probe_runs[key]
    v = np.full(L, np.nan)
    sel = r["meta"].chain.to_numpy() == k
    v[r["meta"].pos.to_numpy()[sel]] = r["p"][sel]
    return v


fig, axes = plt.subplots(len(EX), 3, figsize=(15, 5.4 * len(EX)))
for row, (name, ex) in zip(np.atleast_2d(axes), EX.items()):
    coords = st.layout(st.nested_dot_bracket(ex["L"], ex["parts"]["nested"]))
    y_true = st.paired_labels(ex["L"], ex["pairs"])
    edge = np.where(y_true == 1, "black", "white")
    for ax, key in zip(row, ["trained", "twin", "kmer"]):
        v = probe_values(key, ex["k"], ex["L"])
        st.draw_layout(ax, coords, ex["seq"], ex["parts"]["nested"], values=v, edge=edge, size=34)
        st.overlay_pairs(
            ax, coords, ex["parts"]["pseudoknot"], st.PSEUDOKNOT_STYLE["color"], ls="--", lw=1
        )
        ok = np.isfinite(v)
        ap = average_precision_score(y_true[ok], v[ok])
        ax.set_title(
            f"{name}\n{probe_runs[key]['label']}: AUPRC {ap:.2f} (prevalence {y_true[ok].mean():.2f})"
        )
    st.probability_colorbar(fig, list(row), "probe probability of 'paired'")
fig.suptitle(
    f"Paired/unpaired probe at {layer}, fit on VL1, shown on two TS RNAs (black ring = paired in gold)",
    y=1.0,
)
save(fig, "probe_on_structure")
plt.show()

# %% [markdown]
# **Per-layer curves from the reports.**
# The precomputed table `precomputed_results/reports/position/nucleotide.tsv` has the same probe for every layer of every model.
# The curves show the TS AUPRC per layer for each trained model and its untrained twin.
# Horizontal lines show the k-mer windows, RNAfold and the prevalence.
# The triangle marks the layer chosen by training-side cross-validation.

# %%
nt = st.report("position/nucleotide.tsv")
nt = nt[(nt.dataset == "pdb_ss") & (nt.scheme == "pdb") & (nt.test == "TS")]
curve_models = list(dict.fromkeys(MAP_MODELS + [MODEL]))
fig, axes = plt.subplots(1, len(curve_models), figsize=(4.6 * len(curve_models), 3.8), sharey=True)
kmer = nt[nt.checkpoint_kind == "kmer_window"].set_index("checkpoint").auprc
rnafold = nt[nt.checkpoint_kind == "thermodynamic"].auprc.iloc[0]
prev = nt.prevalence.iloc[0]
for ax, m in zip(np.atleast_1d(axes), curve_models):
    for c, color in [(TRAINED[m], "#1b9e77"), (data.RANDOM, "#7570b3")]:
        d = nt[(nt.model == m) & (nt.checkpoint == c)].sort_values("layer_index")
        name = "untrained twin" if c.startswith(data.RANDOM) else "trained"
        ax.plot(d.layer_index, d.auprc, "o-", color=color, ms=3, label=name)
        sel = d[d.layer == chosen_layer(m, c)]
        ax.plot(sel.layer_index, sel.auprc, "v", color=color, ms=9)
    for kk, ls in zip(kmer.index, [":", "-.", "--"]):
        ax.axhline(kmer[kk], color="#999999", ls=ls, lw=1, label=f"k-mer window {kk}")
    ax.axhline(rnafold, color="black", lw=1.2, label="RNAfold")
    ax.axhline(prev, color="#cccccc", lw=3, label="prevalence")
    ax.set_xlabel("layer (0 = embedding layer)")
    ax.set_title(f"{st.label(m)}: TS AUPRC per layer")
np.atleast_1d(axes)[0].set_ylabel("TS AUPRC (paired vs unpaired)")
np.atleast_1d(axes)[-1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.suptitle(
    "Paired/unpaired probe on PDB TS: trained models against the twin, k-mer windows and RNAfold",
    y=1.05,
)
save(fig, "probe_per_layer")
plt.show()

# %% [markdown]
# **What to look for.**
# For RNA-FM, the trained model is only a little better than its untrained twin and the k-mer window.
# RibonanzaNet (middle and late layers) and the last layers of structRFM are clearly above both controls.
# RNAfold is better than all probes.
# Part of the paired/unpaired signal comes from local sequence: G and C are paired more often, and loops have typical motifs.
# The k-mer window captures this local signal without any model.
#
# **Pitfalls.**
#
# - The prevalence is high (about 72 % paired), so an AUPRC of 0.80 is only a modest gain over chance.
# - VL1 has only 40 chains.
#   With so few chains, the choice of C and of the layer is noisy.
# - The live probe uses a smaller C grid than the reports, so its numbers can differ a little from `nucleotide.tsv`.

# %% [markdown]
# ### 4. Chain properties: does the score depend on the data as well as the model?
#
# **Why.** A mean F1 over a test split depends on the chains in it as well as on the model.
# If F1 follows length, a split with many short chains makes every model look better.
#
# **How.** We correlate the per-chain TS F1 of each selected head with five chain properties: length, GC fraction, pair density (pairs per nucleotide), unresolved fraction and non-canonical pair fraction.
# We use the Spearman correlation rho.
# It is near 1 if two values rise together, near -1 if one falls when the other rises, and near 0 if there is no monotonic relation.
# With 70 chains, only clear correlations (|rho| above about 0.3) are worth a comment.

# %%
props = pdb[pdb.split == "TS"].set_index("id")
props["non_canonical_fraction"] = props.non_canonical / props.n_pairs.clip(lower=1)
covs = [
    ("length", "length (nt)"),
    ("gc", "GC fraction"),
    ("pairs_per_nt", "pairs per nt"),
    ("unresolved_fraction", "unresolved fraction"),
    ("non_canonical_fraction", "non-canonical pair fraction"),
]
fig, axes = plt.subplots(
    len(MAP_RUNS), len(covs), figsize=(3.4 * len(covs), 2.9 * len(MAP_RUNS)), sharey="row"
)
for row, (m, c) in zip(axes, MAP_RUNS):
    f = per_seq[
        (per_seq.model == m) & (per_seq.checkpoint_tag == c) & (per_seq.kind == "best_attn")
    ].set_index("id")
    d = props.join(f[["f1"]], how="inner")
    for ax, (col, xl) in zip(row, covs):
        ax.scatter(d[col], d.f1, s=14, c=np.where(d.ts_hard, "#D55E00", "#0072B2"), alpha=0.8)
        ax.set_title(f"{st.label(m, c)}\n{st.rho_text(d[col], d.f1)}", fontsize=9)
        ax.set_xlabel(xl)
    row[0].set_ylabel("TS F1 per chain")
fig.suptitle(
    "Per-chain attention F1 against chain properties (orange = TS-Hard, blue = other TS)", y=1.0
)
fig.tight_layout()
save(fig, "bias_f1_vs_properties")
plt.show()

# %% [markdown]
# **What to look for.**
# The untrained twin gives the clearest lesson: its F1 falls strongly with length.
# A random map hits more gold pairs by chance in a short chain, because a short chain has fewer candidate pairs.
# The chance level of F1 therefore depends on length, and a set of short chains looks "easier" for every model.
# A strong correlation with length or pair density means that a mean F1 over a set mixes model quality with set composition.
# Two test sets with different length or pair-density distributions then give different mean F1 values for the same model.
#
# **Pitfalls.**
# The non-canonical fraction matters for a gold standard derived from 3D structures.
# No secondary-structure method is expected to find non-canonical pairs from sequence alone, so chains with many of them cap every model.

# %% [markdown]
# ## From QC to interpretation
#
# All six demos follow the same seven steps.
# On the PDB set, each step was:
#
# 1. **Describe.** VL1, TS and TS-Hard, with their lengths, pair kinds, pair densities and unresolved nucleotides (Data).
# 2. **Baseline.** This demo has no covariate-only model yet.
#    Section 4 shows why one is needed: the per-chain F1 follows chain properties such as length.
# 3. **Controls.** The untrained twin, the k-mer window and RNAfold (sections 1 to 3).
# 4. **Select on validation, test once.** Heads and thresholds come from VL1, the probe strength C from cross-validation inside VL1, and the probe layer from the training-side cross-validation of the reports.
#    TS gives only the final numbers.
# 5. **Interpret.** Attention maps after APC, structure drawings and arc diagrams, and the probe painted on the structure (sections 1 to 3).
# 6. **Remove or stratify the confounder.** Unresolved nucleotides are masked, pairs with j - i < 4 are not scored, and TS-Hard marks the chains without a close homologue in the training data of the source study.
# 7. **Report per group.** Section 4 reports the F1 of each chain against its properties.
#    The table below lists the groups that a full report needs.
#
# ### Bias checks
#
# These checks should go with every interpretation result on structure data:
#
# | Bias | Check | How it enters the pipeline |
# |---|---|---|
# | Length | F1 or AUPRC per length bin (for example < 80, 80-150, 150-300, > 300 nt) | Report per-bin values next to the mean; compare models on the same bins |
# | RNA type or family | Per-type scores (ArchiveII types, Rfam families) | Report the mean over types (each type counts once) and the worst type |
# | Pair density, GC | Spearman rho of the per-sequence score with each property | Flag a result if \|rho\| > 0.3; add a covariate-only baseline that uses only length, GC and pair density |
# | Gold-standard kind (3D or comparative) | Separate tables for PDB and ArchiveII; count non-canonical pairs and multiplets | Never pool the two gold standards; score canonical and non-canonical pairs separately |
# | Unresolved nucleotides | Fraction per chain | Mask them in labels and candidates (as here); report how many were masked |
# | Homology between training and test data | Held-out families (leave-one-RNA-type-out, TS-Hard); overlap of eFold and RibonanzaNet training data with PDB (not checked yet) | Show the held-out result next to the random-split result; the gap measures memorisation |
# | Selection on test data | Layer, head, threshold and C chosen on VL1 or by inner cross-validation | Store the selection with the result (as in `precomputed_results/reports/maps/selection/`) |
# | Controls | Untrained twin, k-mer window, RNAfold | A claim needs trained > twin and trained > baseline on the same split |

# %% [markdown]
# ## Takeaways
#
# - A few attention heads of RNA-FM and structRFM track base pairs far above their untrained twins.
#   The signal shows only after symmetrisation and APC, and mostly for long canonical helices.
# - On the PDB set, the paired state is only weakly readable from RNA-FM embeddings, close to the twin and the k-mer window.
#   RibonanzaNet and the late structRFM layers do better, and RNAfold is best.
# - Chain length changes even the chance level of F1: the F1 of the twin falls with length.
#   A fair comparison therefore needs the same chains, per-length reports and controls.

# %% [markdown]
# ## Try it yourself
#
# 1. Set `HEAD = (5, 0)` (layer 6, head 0 of RNA-FM) and `MAP_MODELS = ["rnafm"]`, then run sections 1 and 2 again.
#    Compare the drawing with the drawing of the VL1-selected head.
# 2. Set `MODEL = "structrfm"` and `LAYER = None`, then run section 3.
#    Is the gap between the trained model and its twin larger than for RNA-FM?
# 3. Add the TS chain `"7KVT_B"` to `EXAMPLES` and run the notebook.
#    Count the found, extra and missed pairs for each model.

# %%
print(f"notebook run time: {time.time() - T0:.0f} s")
