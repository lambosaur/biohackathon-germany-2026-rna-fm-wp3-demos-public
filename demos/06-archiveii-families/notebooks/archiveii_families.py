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
# # Demo 06 · ArchiveII families: structure signal per RNA type
#
# This demo applies the methods of demo 05 (PDB structures) to ArchiveII-Nr of Wang et al. (2026): 1,273 RNAs of 9 types with comparative structures.
# It shows how RNA type and length shape both the embeddings and the scores.
# It also measures how much the split design changes the result of a probe.
#
# Run time: about 1 minute on a laptop CPU; section 3 needs about 6 GB of memory.

# %% [markdown]
# ## Why this demo
#
# ArchiveII is a classic benchmark of RNA secondary structures.
# Each RNA belongs to one of 9 **RNA types**, for example tRNA, 5S rRNA or RNase P RNA.
# The types differ in length and GC content, and the RNAs of one type are relatives.
# This gives three traps for interpretation:
#
# - A map that groups RNAs by type can be a map of length.
# - A mean score over all RNAs is mostly a score on the abundant types.
# - A random split puts close relatives into training and test data, so a probe can recognise families instead of learning a general property.
#
# Every result therefore shows a trained model next to its untrained twin and a baseline that needs no model, and every score is broken down by type.
#
# Terms new in this demo (demo 01 explains embedding, pooled embedding, probe and untrained twin; demo 05 explains base pair, attention map, head, APC, F1, AUPRC, k-mer window and RNAfold):
#
# - **Comparative structure**: base pairs inferred from an alignment of related sequences (see Data).
# - **Balanced accuracy**: the mean of the per-type accuracies, so the small types count as much as tRNA.
# - **Transfer design**: heads and thresholds are chosen on the PDB validation split (VL1 of demo 05) and applied unchanged here.
# - **LORTO** (leave-one-RNA-type-out): train on 8 types and test on the 9th, once for each type.
# - **Average precision (AP)**: the AUPRC of the candidate pairs of one RNA.
#   It summarises, without a threshold, how well the high values of a map match the gold pairs.
#
# Questions:
#
# 1. Does an embedding separate RNA types, or only lengths?
# 2. Does the base-pair signal of attention hold for every RNA type, or only for a few?
# 3. How much does the split design change the result of a paired/unpaired probe?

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
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wp3demo import config, data, structure as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)
T0 = time.time()

# %% [markdown]
# ### Parameters
#
# Change these values to repeat the analysis with another model or layer.
# The ArchiveII attention maps are in the folder `precomputed_maps` of `config.toml`.

# %%
MODEL = "rnafm"  # model for PCA, the example map and the live probe
PCA_LAYER = None  # None: last layer of MODEL
# None: the layer chosen by training-side cross-validation in reports/position (LORTO)
PROBE_LAYER = None
MAP_MODELS = ["ribonanzanet", "structrfm", "rnafm"]  # trained models in the per-type attention figure
EXAMPLE_TYPE = "5s"  # the example map shows the RNA of this type with the median length
KMER_K = 3  # half-width of the k-mer window in the live probe (window = 2k + 1 nucleotides)
PROBE_C = 1e-3  # fixed regularisation strength of the live probe (set in advance, not tuned)
N_TRAIN = 20_000  # training nucleotides per fold in the live probe (random sample, seed 0)
SEED = 0
MIN_SEP = 4  # pairs with j - i < MIN_SEP are not scored (same rule as the reports)
# True: also save the figures as PNG files in the folder "figures" of config.toml
SAVE_FIGURES = False

# %% [markdown]
# ### Initialization

# %%
st.setup_style()
FIG_DIR = config.path("figures") / "06-archiveii-families"
if SAVE_FIGURES:
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure to FIG_DIR if SAVE_FIGURES is True."""
    if SAVE_FIGURES:
        fig.savefig(FIG_DIR / f"{name}.png")


TRAINED = {m: data.trained(m) for m in set(MAP_MODELS + [MODEL])}
rng = np.random.default_rng(SEED)
print(config.summary())

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# ArchiveII structures are **comparative** structures.
# Experts aligned many related sequences of one RNA family and kept the base pairs that the family conserves.
# The strongest evidence is **covariation**: both partners of a pair mutate together, so that the pair stays.
# This gold standard differs from the 3D-derived PDB set of demo 05 (PDB structures):
#
# - It has almost only canonical pairs (A-U, G-C, G-U) and no multiplets.
# - Every nucleotide has a label (no unresolved nucleotides).
# - It can miss tertiary contacts that only a 3D structure shows.
#
# ArchiveII-Nr is a non-redundant version: very similar sequences were removed.
# Related sequences of the same type are still in the set, so a random split puts close relatives into training and test data.
#
# The set has no train/test split of its own, so the reports use two designs instead.
# Attention heads follow the transfer design: they were chosen on PDB VL1 and applied unchanged here.
# The probes use LORTO: train on 8 types, test on the 9th, 9 times.
#
# Known issue: the training data of eFold and RibonanzaNet can overlap the ArchiveII structures.
# We have not checked this, so read their scores here as possibly optimistic.

# %%
cov = data.covariates("wang2026", "archiveii_nr", "all").rename(columns={"label": "rna_type"})
seqs = data.sequences("wang2026", "archiveii_nr", "all")
arch = cov.merge(seqs, on="id")
GOLD = st.gold("archiveii_nr")
summ = pd.DataFrame(
    [st.structure_summary(s, GOLD[i][0], None, MIN_SEP) for i, s in zip(arch.id, arch.sequence)]
)
arch = pd.concat([arch, summ.drop(columns=["length", "gc"])], axis=1)
# types ordered by length
TYPES = arch.groupby("rna_type").length.median().sort_values().index.tolist()
PALETTE = st.make_categorical_palette(TYPES)

by_type = (
    arch.groupby("rna_type")
    .agg(
        rnas=("id", "size"),
        length_median=("length", "median"),
        length_min=("length", "min"),
        length_max=("length", "max"),
        gc_mean=("gc", "mean"),
        pairs_per_nt=("pairs_per_nt", "mean"),
        paired_fraction=("paired_fraction", "mean"),
        pseudoknot_pairs=("pseudoknot_pairs", "sum"),
        non_canonical=("non_canonical", "sum"),
        multiplet_nt=("multiplet_nt", "sum"),
        n_pairs=("n_pairs", "sum"),
    )
    .loc[TYPES]
)
by_type.loc["all"] = [
    len(arch),
    arch.length.median(),
    arch.length.min(),
    arch.length.max(),
    arch.gc.mean(),
    arch.pairs_per_nt.mean(),
    arch.paired_fraction.mean(),
    arch.pseudoknot_pairs.sum(),
    arch.non_canonical.sum(),
    arch.multiplet_nt.sum(),
    arch.n_pairs.sum(),
]
by_type.round(3)

# %% [markdown]
# How to read the table:
#
# - The types are sorted by median length, from tRNA (about 77 nt) to 23S rRNA domains and group I introns (several hundred nt).
# - The types have very different sizes: 319 tRNAs, but only 11 23S rRNA domains and 17 telomerase RNAs.
#   A mean over all RNAs is therefore mostly a mean over tRNA, RNase P, SRP, 5S and tmRNA.
# - `pseudoknot_pairs` and `non_canonical` count over all RNAs of the type.

# %% [markdown]
# ### Quality checks (QC)
#
# The types differ in length, GC content and pair density.
# Each of these properties can explain a grouping or a score without any help from the model.
# We therefore look at them per type before we interpret anything.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
for ax, col, yl in zip(
    axes, ["length", "gc", "pairs_per_nt"], ["length (nt)", "GC fraction", "base pairs per nt"]
):
    vals = [arch.loc[arch.rna_type == t, col] for t in TYPES]
    bp_ = ax.boxplot(vals, patch_artist=True, widths=0.6, medianprops={"color": "black"})
    for patch, t in zip(bp_["boxes"], TYPES):
        patch.set_facecolor(PALETTE[t])
    ax.set_xticks(
        range(1, len(TYPES) + 1),
        [f"{t}\n({(arch.rna_type == t).sum():,})" for t in TYPES],
        fontsize=8,
    )
    ax.set_ylabel(yl)
axes[0].set_title("Length differs strongly between RNA types")
axes[1].set_title("GC fraction by RNA type")
axes[2].set_title("Pair density by RNA type")
fig.suptitle("ArchiveII-Nr: 1,273 RNAs of 9 types (number of RNAs in brackets)", y=1.04)
save(fig, "data_by_type")
plt.show()

# %% [markdown]
# ### Load the data with `wp3demo.data`
#
# This demo reads pooled embeddings, k-mer frequencies, two kinds of precomputed attention maps and, in section 3, per-nucleotide embeddings of one layer.

# %%
pooled = data.pooled(MODEL, TRAINED[MODEL], "wang2026", "archiveii_nr", "all")
print(
    "pooled embeddings X:",
    pooled["X"].shape,
    "= (RNAs, layers, dimensions); one mean vector per RNA and layer",
)
kmer = data.pooled("kmer", "k1-4", "wang2026", "archiveii_nr", "all")
print("k-mer baseline X:", kmer["X"].shape, "= frequencies of all 1- to 4-mers (340 features)")
maps = data.Maps(MODEL, TRAINED[MODEL], "archiveii_nr", "all", "attention_headmean")
print(
    "head-mean attention of RNA 0:",
    maps.get(0).shape,
    "= (L, L, layers): the mean over the heads of each layer",
)
best = data.Maps(MODEL, TRAINED[MODEL], "archiveii_nr", "all", "attention_best")
print(
    "selected head of RNA 0:",
    best.get(0).shape,
    "= (L, L, 1): raw attention of the head chosen on PDB VL1",
)
print(
    "per-nucleotide files are large (RNA-FM: 4.8 GB); data.nucleotide(..., layers=[...]) keeps one layer"
)
assert list(pooled["id"]) == list(arch.id)

# %% [markdown]
# ## Analysis

# %% [markdown]
# ### 1. Embedding maps: do embeddings separate RNA types or lengths?
#
# **Why.** If a model groups RNAs by type, it may "understand" the type, or it may only see that the types differ in length and GC.
# A PCA coloured by type cannot tell these two apart.
# A classifier that sees only length and GC can.
#
# **How.** A pooled embedding is one vector per RNA, the mean of its per-nucleotide vectors.
# PCA finds the directions in which these vectors vary most: PC1 has the largest variance, PC2 the next one.
# We plot every RNA on PC1 and PC2 and colour it by type and by length.
# We do this for the trained model, its untrained twin and the k-mer frequencies.
# Then we measure two things with 5-fold cross-validation (no tuning):
# how well a simple classifier predicts the RNA type from each representation, and how well the same classifier does with only length and GC as input.

# %%
pca_layer = PCA_LAYER or pooled["layer"][-1]


def pooled_layer(model: str, checkpoint: str, layer: str) -> np.ndarray:
    p = data.pooled(model, checkpoint, "wang2026", "archiveii_nr", "all")
    return p["X"][:, list(p["layer"]).index(layer)]


reps = {
    st.label(MODEL, TRAINED[MODEL]): pooled_layer(MODEL, TRAINED[MODEL], pca_layer),
    st.label(MODEL, data.RANDOM): pooled_layer(MODEL, data.RANDOM, pca_layer),
    "k-mer frequencies (k = 1-4)": kmer["X"][:, 0],
}
y_type = arch.rna_type.to_numpy()
log_len = np.log10(arch.length.to_numpy())

fig, axes = plt.subplots(len(reps), 2, figsize=(12, 4.2 * len(reps)))
pcs_store = {}
for row, (name, X) in zip(axes, reps.items()):
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=10, random_state=SEED).fit(Z)
    pcs = pca.transform(Z)
    pcs_store[name] = (pcs, pca.explained_variance_ratio_)
    st.plot_pca_2d(
        row[0],
        pcs,
        pca.explained_variance_ratio_,
        labels=y_type,
        colors_labels=PALETTE,
        title=f"{name}, coloured by RNA type",
    )
    st.plot_pca_2d(
        row[1],
        pcs,
        pca.explained_variance_ratio_,
        values=log_len,
        cmap="viridis",
        title=f"{name}: PC1 vs length {st.rho_text(pcs[:, 0], log_len)}",
        cbar_label="log10 length",
    )
axes[0, 0].legend(frameon=False, fontsize=7, markerscale=2, loc="best")
fig.suptitle(f"PCA of pooled embeddings ({pca_layer}) on ArchiveII-Nr: types and lengths", y=1.0)
fig.tight_layout()
save(fig, "pca_type_length")
plt.show()

# %%
cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
inputs = dict(reps)
inputs["length + GC only"] = np.column_stack([log_len, arch.gc.to_numpy()])
for name, X in inputs.items():
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    acc = cross_val_score(clf, X, y_type, cv=cv5, scoring="balanced_accuracy")
    knn = cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        X,
        y_type,
        cv=cv5,
        scoring="balanced_accuracy",
    )
    r2 = (
        cross_val_score(
            make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))),
            X,
            log_len,
            cv=5,
            scoring="r2",
        )
        if name != "length + GC only"
        else np.array([np.nan])
    )
    rows.append(
        {
            "input": name,
            "type: logistic regression": acc.mean(),
            "type: 5 nearest neighbours": knn.mean(),
            "log length: ridge R2": r2.mean(),
        }
    )
sep = pd.DataFrame(rows).set_index("input")
print(f"chance level of balanced accuracy with {len(TYPES)} types: {1 / len(TYPES):.3f}")
sep.round(3)

# %% [markdown]
# The two `type` columns give the balanced accuracy of two classifiers.
# The column `log length: ridge R2` gives the R² of a ridge model that predicts log length from each input.
#
# **What to look for.**
#
# - If "length + GC only" already predicts the type well, then a model that separates types may only encode length and composition.
# - If the untrained twin separates types almost as well as the trained model, the separation comes from the input statistics (k-mer content, length) and not from learning.
# - If PC1 follows length closely, the main direction of variation in the embedding is a length signal.
#   Any analysis that colours a PCA by type must then check length first.
#
# **With the default parameters** (RNA-FM, last layer) all three effects are visible.
# PC1 of RNA-FM follows length (Spearman rho about 0.8).
# RNA-FM still predicts the type far better (balanced accuracy about 0.97) than length and GC (about 0.36).
# It also beats the twin (about 0.74) and the k-mer frequencies (about 0.85).
# The untrained twin predicts length almost perfectly (R2 close to 1): length is in every pooled embedding, trained or not.
#
# **Pitfalls.**
# Cross-validation here is random over RNAs.
# Close relatives of one family are in training and test folds at the same time, so the accuracy measures the recognition of known families.
# Section 3 shows how much such a split inflates a result.

# %% [markdown]
# ### 2. Attention per RNA type: does the base-pair signal hold for every type?
#
# **Why.** A mean F1 over all 1,273 RNAs is mostly a mean over the abundant types.
# A head can work well on tRNA and fail on long RNAs, and the overall mean hides this.
#
# **How.** We use the transfer design.
# The head and threshold of each model were chosen on PDB VL1 in demo 05 (PDB structures) and applied unchanged to all ArchiveII RNAs.
# `precomputed_results/reports/maps/archiveii_by_rna_type.tsv` gives the mean F1 per RNA type.

# %%
bt = st.report("maps/archiveii_by_rna_type.tsv")
runs = [(m, TRAINED[m]) for m in MAP_MODELS] + [(MODEL, data.RANDOM)]
fig, ax = plt.subplots(figsize=(14, 4.2))
w = 0.8 / len(runs)
x = np.arange(len(TYPES) + 1)
for k, (m, c) in enumerate(runs):
    d = bt[(bt.model == m) & (bt.checkpoint_tag == c) & (bt.pick == "best_attn")].set_index(
        "rna_type"
    )
    vals = d.reindex(TYPES + ["all"]).f1_mean
    color = (
        "#bbbbbb" if c.startswith(data.RANDOM) else st.make_categorical_palette(MAP_MODELS, "Set2")[m]
    )
    ax.bar(
        x + (k - (len(runs) - 1) / 2) * w,
        vals,
        width=w,
        color=color,
        label=f"{st.label(m, c)} ({d.unit.iloc[0]})",
    )
ax.set_xticks(
    x,
    [
        f"{t}\n{int(by_type.loc[t, 'length_median'])} nt, n = {int(by_type.loc[t, 'rnas']):,}"
        for t in TYPES + ["all"]
    ],
    fontsize=8,
)
ax.set_ylabel("mean F1 per RNA")
ax.legend(frameon=False, ncol=2, fontsize=8)
ax.set_title(
    "Attention F1 by RNA type (head and threshold chosen on PDB VL1; types sorted by median length)"
)
save(fig, "attention_f1_by_type")
plt.show()

# %% [markdown]
# **What to look for.**
# For the two language models (RNA-FM, structRFM), the F1 changes strongly between RNA types.
# Short, abundant types with well-known structures (tRNA, 5S rRNA) score high.
# Group I introns and telomerase RNA score close to zero for RNA-FM and low for structRFM.
# RibonanzaNet is more even across types; a pair track that was trained on chemical-mapping data biases its attention.
# tRNA and 5S rRNA are also common in the pretraining data of the language models.
# A high per-type F1 can thus partly reflect known families.
#
# Next we plot the per-RNA F1 of `MODEL` against length, coloured by type.
# The per-RNA counts come from `scores.tsv.gz` next to the ArchiveII maps.

# %%
sel = st.selection(MODEL, TRAINED[MODEL])["best_attn"]
scores = pd.read_csv(best.dir / "scores.tsv.gz", sep="\t")
s1 = scores[
    (scores.kind == "attn")
    & (scores.layer == sel["layer"])
    & (scores.unit.astype(str) == str(sel["head"]))
].copy()
s1["f1"] = 2 * s1.tp / (2 * s1.tp + s1.fp + s1.fn).clip(lower=1)
s1 = s1[s1.n_pos > 0]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for t in TYPES:
    d = s1[s1.rna_type == t]
    axes[0].scatter(d.length, d.f1, s=9, color=PALETTE[t], alpha=0.7, label=t)
axes[0].set_xscale("log")
axes[0].set_xlabel("length (nt, log scale)")
axes[0].set_ylabel("F1 per RNA")
axes[0].set_title(
    f"{st.label(MODEL)} layer {sel['layer_index'] + 1}, head {sel['head']}: all RNAs, "
    f"{st.rho_text(s1.length, s1.f1)}"
)
axes[0].legend(frameon=False, fontsize=7, ncol=3, markerscale=2)
within = []
for t in TYPES:
    d = s1[s1.rna_type == t]
    if len(d) >= 10:
        within.append({"rna_type": t, "rho": spearmanr(d.length, d.f1)[0], "n": len(d)})
within = pd.DataFrame(within)
axes[1].bar(within.rna_type, within.rho, color=[PALETTE[t] for t in within.rna_type])
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_ylabel("Spearman rho (length, F1) within type")
axes[1].set_title("Spearman rho of length and F1 inside each type (types with >= 10 RNAs)")
save(fig, "f1_vs_length_by_type")
plt.show()

# %% [markdown]
# **What to look for.**
# Across all RNAs, F1 falls with length.
# Inside some types (for example 5S, SRP and 23S domains), F1 also falls with length.
# Inside other types (tRNA, 16S, RNase P), there is no clear relation.
# The overall "length effect" is therefore partly a "type effect": long types are hard, and they are long.
# A per-type report with length bins inside each type separates the two; a single mean over all RNAs mixes them.

# %% [markdown]
# **One RNA in detail.**
# The precomputed ArchiveII maps include the mean over all heads of each layer (`attention_headmean`) and the selected head (`attention_best`).
# We compare them on one RNA with the average precision (AP) over all its candidate pairs.
# A random map gets an AP close to the fraction of candidates that are gold pairs.

# %%
ex_k = int(
    (arch[arch.rna_type == EXAMPLE_TYPE].length - arch[arch.rna_type == EXAMPLE_TYPE].length.median())
    .abs()
    .idxmin()
)
ex = arch.loc[ex_k]
pairs = GOLD[ex.id][0]
L = int(ex.length)
mask = st.candidate_mask(L, None, MIN_SEP)
gold_m = st.scored_pairs(pairs, None, MIN_SEP)
ytrue = data.pair_matrix(L, gold_m)[mask]
li = sel["layer_index"]
panels = [("gold base pairs", data.pair_matrix(L, pairs).astype(float), None, "Greys")]
for c in [TRAINED[MODEL], data.RANDOM]:
    hm = data.Maps(MODEL, c, "archiveii_nr", "all", "attention_headmean").get(ex_k)[:, :, li]
    bh = data.Maps(MODEL, c, "archiveii_nr", "all", "attention_best").get(ex_k)[:, :, 0]
    s_sel = st.selection(MODEL, c)["best_attn"]
    for title, A in [
        (f"{st.label(MODEL, c)}\nmean of all heads, layer {li + 1}", hm),
        (
            f"{st.label(MODEL, c)}\nselected head (layer {s_sel['layer_index'] + 1}, head {s_sel['head']})",
            bh,
        ),
    ]:
        S = st.unit_score(A)
        ap = average_precision_score(ytrue, S[mask])
        panels.append((f"{title}, APC\nAP {ap:.2f} (random {ytrue.mean():.3f})", S, gold_m, "magma"))
fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.2), layout="constrained")
for ax, (title, M, g, cmap) in zip(axes, panels):
    if g is not None:
        M = np.where(np.triu(np.ones_like(M, bool), 1), M, np.nan)
    st.show_matrix(ax, M, title, cmap=cmap, gold_pairs=g)
fig.suptitle(
    f"{ex['name']} ({EXAMPLE_TYPE}, {L} nt): mean of all heads against the selected head, "
    "APC maps (red circles = gold pairs)"
)
save(fig, "example_map")
plt.show()

# %% [markdown]
# **What to look for.**
# Compare the AP of the head mean with the AP of the selected head.
#
# **Pitfalls.**
# The mean over heads mixes the one useful head with many heads that do other things.
# A map that looks free of structure after averaging can still contain one structure head.
# Always check single heads, and choose them on held-out data.

# %% [markdown]
# ### 3. Split design: random split against leave-one-RNA-type-out
#
# **Why.** A random split puts RNAs of every type into training and test data.
# The probe can then learn type-specific patterns (for example "this tRNA motif is paired") and reuse them on close relatives.
# A good score on a random split can therefore reflect family recognition more than a general pairing signal.
#
# **How.** A LORTO split tests on a type that the probe never saw.
# The difference between the two designs is the part of the result that depends on known families.
# The live mini-demo uses one model, one layer and a logistic-regression probe with a fixed C.
# The random split has 5 folds over RNAs (whole RNAs stay together); LORTO has 9 folds, one per type.
# To keep the run short, each fold trains on a random sample of `N_TRAIN` nucleotides from its training RNAs.
# The test uses all nucleotides of the test RNAs.
# We do the same for a k-mer window baseline.

# %%
pos = st.report("position/summary_position.tsv")


def lorto_layer(model: str, checkpoint: str) -> str:
    r = pos[
        (pos.model == model)
        & (pos.checkpoint == checkpoint)
        & (pos.family == "nucleotide")
        & (pos.scheme == "lorto")
        & (pos.test == "pooled")
    ]
    return r.layer_cv.iloc[0]


probe_layer = PROBE_LAYER or lorto_layer(MODEL, TRAINED[MODEL])
print(f"probe layer: {probe_layer} (chosen by training-side cross-validation in reports/position)")
t = time.time()
nuc = data.nucleotide(MODEL, TRAINED[MODEL], "wang2026", "archiveii_nr", "all", layers=[probe_layer])
X_emb = nuc["X"][:, 0]
off = nuc["offset"]
del nuc
assert len(off) == len(arch) + 1
lengths = np.diff(off)
rna_of_nt = np.repeat(np.arange(len(arch)), lengths)
type_of_nt = arch.rna_type.to_numpy()[rna_of_nt]
y_nt = np.concatenate([st.paired_labels(int(L_), GOLD[i][0]) for i, L_ in zip(arch.id, lengths)])
X_kmer = np.concatenate([st.kmer_window(s, KMER_K) for s in arch.sequence])
print(
    f"loaded {X_emb.shape[0]:,} nucleotides x {X_emb.shape[1]} dimensions in {time.time() - t:.0f} s; "
    f"paired fraction {y_nt.mean():.3f}"
)


def run_design(X: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Fit on a sample of each fold's training nucleotides; return out-of-fold probabilities."""
    p = np.full(len(y_nt), np.nan)
    for train_rna, test_rna in folds:
        tr = np.flatnonzero(np.isin(rna_of_nt, train_rna))
        tr = rng.choice(tr, size=min(N_TRAIN, len(tr)), replace=False)
        te = np.flatnonzero(np.isin(rna_of_nt, test_rna))
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=3000))
        clf.fit(X[tr], y_nt[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


rna_idx = np.arange(len(arch))
random_folds = [
    (rna_idx[a], rna_idx[b])
    for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(rna_idx, groups=rna_idx)
]
lorto_folds = [(rna_idx[arch.rna_type != t], rna_idx[arch.rna_type == t]) for t in TYPES]
preds = {}
for rep_name, X in [
    (st.label(MODEL, TRAINED[MODEL]), X_emb),
    (f"k-mer window (k = {KMER_K})", X_kmer),
]:
    for design, folds in [("random split", random_folds), ("leave one type out", lorto_folds)]:
        preds[(rep_name, design)] = run_design(X, folds)
del X_emb

rows = []
for (rep_name, design), p in preds.items():
    for t in TYPES:
        m = type_of_nt == t
        rows.append(
            {
                "input": rep_name,
                "design": design,
                "rna_type": t,
                "auprc": average_precision_score(y_nt[m], p[m]),
                "prevalence": y_nt[m].mean(),
            }
        )
live = pd.DataFrame(rows)
live_summary = live.groupby(["input", "design"]).auprc.mean().unstack()
live_summary["gap (random - LORTO)"] = (
    live_summary["random split"] - live_summary["leave one type out"]
)
print("mean over the 9 types of the per-type AUPRC (each type counts once):")
live_summary.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2), sharey=True)
for ax, rep_name in zip(axes, live.input.unique()):
    d = (
        live[live.input == rep_name]
        .pivot(index="rna_type", columns="design", values="auprc")
        .loc[TYPES]
    )
    prev = (
        live[(live.input == rep_name) & (live.design == "random split")]
        .set_index("rna_type")
        .prevalence.loc[TYPES]
    )
    xx = np.arange(len(TYPES))
    ax.bar(
        xx - 0.2,
        d["random split"],
        width=0.4,
        color="#66c2a5",
        label="random split (5 folds over RNAs)",
    )
    ax.bar(
        xx + 0.2, d["leave one type out"], width=0.4, color="#fc8d62", label="leave one RNA type out"
    )
    ax.scatter(
        xx, prev, marker="_", s=300, color="black", label="prevalence (chance level)", zorder=3
    )
    ax.set_xticks(xx, TYPES, fontsize=8)
    gap = live_summary.loc[rep_name, "gap (random - LORTO)"]
    ax.set_title(f"{rep_name}: type-mean AUPRC gap random - LORTO = {gap:+.3f}")
    ax.set_ylim(0.3, 1)
axes[0].set_ylabel("AUPRC paired vs unpaired")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle(
    f"Live probe at {probe_layer} (C = {PROBE_C:g}, {N_TRAIN:,} training nucleotides per fold): "
    "the split design changes the result",
    y=1.03,
)
save(fig, "split_design_live")
plt.show()

# %% [markdown]
# **The full numbers from the reports.**
# `precomputed_results/reports/position/nucleotide.tsv` has the LORTO probe for every model, layer and type, fit on all training nucleotides with C chosen by inner cross-validation.
# The figure shows the per-type AUPRC at the layer chosen by training-side cross-validation, for the trained model and its untrained twin.
# It also shows the k-mer window (k = 3) and RNAfold, which needs no training and is therefore the same under every split.

# %%
nt = st.report("position/nucleotide.tsv")
lor = nt[(nt.dataset == "archiveii_nr") & (nt.scheme == "lorto")]
rows = []
for m, c in [(MODEL, TRAINED[MODEL]), (MODEL, data.RANDOM)]:
    lay = lorto_layer(m, c)
    d = lor[(lor.model == m) & (lor.checkpoint == c) & (lor.layer == lay) & lor.test.isin(TYPES)]
    rows += [
        {"input": f"{st.label(m, c)} ({lay})", "rna_type": r.test, "auprc": r.auprc}
        for r in d.itertuples()
    ]
d = lor[(lor.checkpoint_kind == "kmer_window") & (lor.checkpoint == "k3") & lor.test.isin(TYPES)]
rows += [{"input": "k-mer window k3", "rna_type": r.test, "auprc": r.auprc} for r in d.itertuples()]
rf = nt[
    (nt.dataset == "archiveii_nr") & (nt.checkpoint_kind == "thermodynamic") & nt.test.isin(TYPES)
]
rf = rf.drop_duplicates("test")  # the table lists each RNAfold type row twice (identical values)
rows += [
    {"input": "RNAfold (no training)", "rna_type": r.test, "auprc": r.auprc} for r in rf.itertuples()
]
rep = pd.DataFrame(rows).pivot(index="rna_type", columns="input", values="auprc").loc[TYPES]
prev_t = (
    live[(live.input == live.input.iloc[0]) & (live.design == "random split")]
    .set_index("rna_type")
    .prevalence
)
fig, ax = plt.subplots(figsize=(14, 4.2))
cols = rep.columns.tolist()
colors = {
    c_: (
        "#7570b3"
        if "twin" in c_
        else "black"
        if "RNAfold" in c_
        else "#999999"
        if "k-mer" in c_
        else "#1b9e77"
    )
    for c_ in cols
}
for k, c_ in enumerate(cols):
    ax.bar(
        np.arange(len(TYPES)) + (k - (len(cols) - 1) / 2) * 0.2,
        rep[c_],
        width=0.2,
        label=c_,
        color=colors.get(c_),
    )
ax.scatter(
    np.arange(len(TYPES)),
    prev_t.loc[TYPES],
    marker="_",
    s=400,
    color="red",
    label="prevalence",
    zorder=3,
)
ax.set_xticks(np.arange(len(TYPES)), TYPES)
ax.set_ylim(0.3, 1)
ax.set_ylabel("LORTO AUPRC (held-out type)")
means = rep.mean().round(3).to_dict()
ax.set_title(
    "Reports: paired/unpaired probe per held-out RNA type. Mean over types: "
    + ", ".join(f"{k_} {v:.2f}" for k_, v in means.items()),
    fontsize=9,
)
ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
save(fig, "lorto_report_by_type")
plt.show()
rep.round(3)

# %% [markdown]
# **What to look for.**
#
# - Under LORTO, the trained model is clearly above its untrained twin and above the k-mer window on most types.
#   This is the strongest evidence in this notebook that pretraining put pairing information into the embeddings.
# - The random split gives higher numbers for both the model and the k-mer window.
#   The gap is the part that comes from known families.
#   For the paired/unpaired probe the gap is small: about 0.02 for RNA-FM and 0.01 for the k-mer window (default parameters).
#   Pairing is a local, general property.
#   Tasks that depend on family identity can show much larger gaps, so always run both designs.
# - RNAfold is still the best single method on most types.
#
# **Pitfalls.**
#
# - The live demo uses a sample of the training nucleotides and a fixed C, so its numbers are lower bounds and differ from the reports.
# - Types with few RNAs (23S, telomerase) give noisy per-type numbers.
# - The pooled AUPRC over all LORTO folds mixes 9 different models; use the mean over types (as here).

# %% [markdown]
# ## From QC to interpretation
#
# All six demos follow the same seven steps.
# On ArchiveII-Nr, each step was:
#
# 1. **Describe.** 9 RNA types with their sizes, lengths, GC contents and pair densities, and a comparative gold standard with almost only canonical pairs (Data).
# 2. **Baseline.** A classifier that sees only length and GC sets the bar for type separation (section 1).
# 3. **Controls.** The untrained twin and the k-mer frequencies (section 1), the k-mer window and RNAfold (section 3).
# 4. **Select on validation, test once.** Heads and thresholds come from PDB VL1 (transfer design), the probe layer from the training-side cross-validation of the reports, and the live probe uses a fixed C.
#    Nothing is chosen on ArchiveII.
# 5. **Interpret.** PCA maps, attention F1 per type, the attention maps of one RNA and the paired/unpaired probe (sections 1 to 3).
# 6. **Remove or stratify the confounder.** LORTO holds out whole types (section 3).
#    The within-type correlation of F1 with length separates the length effect from the type effect (section 2).
# 7. **Report per group.** F1 and AUPRC per type, the mean over types (each type counts once) and the number of RNAs per type.
#
# ### Bias checks
#
# ArchiveII shows three biases that change interpretation results: RNA type, length (mostly through type) and family overlap between training and test data.
# These checks should go with every interpretation result on it:
#
# | Bias | Check | How it enters the pipeline |
# |---|---|---|
# | RNA type | Per-type scores and per-type sample sizes | Report the mean over types (each type counts once), the worst type and n per type |
# | Length | Per-length-bin scores inside each type | Compare models within type and length bin; report the within-type correlation with length |
# | Composition (length, GC) | Predict the label from length and GC only | Every "embedding encodes X" claim must beat this covariate-only baseline |
# | Family overlap | Random split against held-out types or families (LORTO, held-out Rfam families) | Report both; the held-out number is the headline, the gap estimates memorisation |
# | Gold-standard kind | Comparative (ArchiveII) against 3D-derived (PDB) | Keep them in separate tables; check that a method ranks models the same way on both |
# | Pretraining overlap | ArchiveII families are common in RNAcentral, the pretraining source of RNA-FM; eFold and RibonanzaNet training data not checked against ArchiveII | Treat ArchiveII scores of these models as optimistic; prefer TS-Hard and held-out types |
# | Selection | Head, layer and threshold from PDB VL1 or inner cross-validation | Never select on ArchiveII if ArchiveII is the test set |

# %% [markdown]
# ## Takeaways
#
# - The pooled embedding of RNA-FM separates RNA types far better than length and GC, the untrained twin or the k-mer frequencies.
#   Its first principal component also follows length.
#   Random cross-validation measures the recognition of known families.
# - The attention-based base-pair F1 of the language models depends strongly on the RNA type.
#   tRNA and 5S score high, while group I introns and telomerase RNA score low, so results need a per-type report.
# - For the paired/unpaired probe, the held-out-type (LORTO) result is the fair headline.
#   RNA-FM is clearly above its twin and the k-mer window, and below RNAfold.
#   The random split adds only a little here.

# %% [markdown]
# ## Try it yourself
#
# 1. Set `MODEL = "structrfm"` and run sections 1 to 3 again.
#    Does structRFM separate RNA types better than RNA-FM after you account for length?
# 2. Set `PCA_LAYER = "body_1"` and compare the PCA with the last layer.
#    Is PC1 more or less correlated with length in the first layer?
# 3. Set `EXAMPLE_TYPE = "tRNA"` and then `"grp1"`.
#    Compare the AP of the selected head on the two RNAs, and relate it to the per-type F1 in section 2.

# %%
print(f"notebook run time: {time.time() - T0:.0f} s")
