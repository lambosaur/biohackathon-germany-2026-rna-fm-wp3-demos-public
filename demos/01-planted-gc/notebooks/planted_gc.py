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
# # Demo 01 · planted_gc: a dataset with a known answer
#
# In this dataset we planted a motif in some sequences, so we know the correct answer.
# We use it to show how a simple sequence property, here GC content, can look like a signal that a model learned.
# The demo also introduces the terms and the seven analysis steps that all other demos use.
#
# Run time: about 2 minutes on a laptop CPU.

# %% [markdown]
# ## Why this demo
#
# Some sequences carry a planted motif and some do not.
# In `planted_gc`, the two groups also differ in GC content.
# In `planted_gc_matched`, the two groups have the same GC content.
# A model that only "sees" GC content can therefore separate the groups in `planted_gc`, without any knowledge of the motif.
# The pair of datasets lets us measure how much of a result comes from the motif and how much comes from GC content.
#
# Real datasets have the same problem, but there we do not know the answer.
# The steps that we use here are the steps that you need on real data.
#
# Terms used in this demo and in all other demos:
#
# - **Embedding**: the list of numbers (a vector) that a model computes for its input.
# - **Pooled embedding**: the mean of the per-nucleotide vectors, so one vector per sequence.
# - **Layer**: one processing step of the model.
#   `stem` is the input layer, `body_1` to `body_N` are the next steps.
#   Each layer gives its own pooled embedding.
# - **Probe**: a small linear model that predicts a target from the embedding.
#   If the probe works on new sequences, the embedding contains the target in a linear form.
# - **Untrained twin** (`random-seed0`): the same model with random weights and no training.
#   It shows what the architecture alone gives.
# - **k-mer control**: the frequencies of all words of 1 to 4 nucleotides.
#   It is a simple baseline that needs no model.
# - **Covariate**: a simple property of each sequence, such as length or GC content.
# - **Covariate-only model**: a probe that sees only the covariates, never the embedding.
# - **Confounder**: a property that differs between the groups and is not the property of interest.
#   Here the confounder is GC content.
# - **AUROC**: the chance that a random positive sequence gets a higher score than a random negative one.
#   0.5 is chance level and 1.0 is perfect.
# - **R²**: the fraction of the target variance that the probe explains.
#   0 is no better than the mean and 1 is perfect.
#
# Questions:
#
# 1. Do PCA and UMAP maps show the motif or the GC content?
# 2. Which layer of which model contains the motif, compared with the untrained twin and the k-mer control?
# 3. Does the motif signal stay when we remove GC content from the embedding?
#
# The section "From QC to interpretation" at the end puts the answers together in seven steps.
# Every demo ends with the same seven steps, applied to its own dataset.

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

from wp3demo import config, data, pooled as P

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% [markdown]
# ### Parameters
#
# Change `MODEL` to any folder name in `precomputed/` (see `data.models()`).
# `LAYER` is the layer of the PCA and UMAP maps: a name such as `"body_6"`, or `"last"`.
# The probes always test every layer and choose one on the validation split.

# %%
MODEL = "rnafm"  # main model of the maps
SECOND_MODEL = "structrfm"  # second model for the probes
LAYER = "last"  # layer of the PCA and UMAP maps
COLLECTION = "denbi-rna-fm"
DATASETS = ["planted_gc", "planted_gc_matched"]
SEED = 0

# %% [markdown]
# ### Initialization

# %%
P.setup_style()
t_start = time.time()
ENTRIES = [("k-mer", "kmer", "k1-4")]
for m in (MODEL, SECOND_MODEL):
    ENTRIES += [(m, m, data.trained(m)), (f"{m} untrained", m, data.RANDOM)]
COLOURS = P.make_categorical_palette([e[0] for e in ENTRIES], "tab10")
print(config.summary())
logger.info("entries: %s", [e[0] for e in ENTRIES])

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# Each sequence is a synthetic RNA of about 200 nucleotides.
# The label is 1 if the sequence carries the planted motif UGCAUG, and 0 if not.
# UGCAUG is the binding motif of the RBFOX splicing regulators.
# The sequences come from the hackathon recipes (`denbi-rna-fm`).
# Each dataset has a train, a validation (`val`) and a test split.
#
# - The **train** split fits every probe.
# - The **validation** split chooses the settings: the ridge strength and the layer.
# - The **test** split gives the final score, once.
#
# Keep this order.
# A layer chosen on the test split gives a test score that is too high.

# %%
covs = {ds: {s: data.covariates(COLLECTION, ds, s) for s in P.SPLITS} for ds in DATASETS}
rows = []
for ds in DATASETS:
    for s in P.SPLITS:
        c = covs[ds][s]
        rows.append(
            {
                "dataset": ds,
                "split": s,
                "sequences": f"{len(c):,}",
                "label 1 (%)": round(100 * c.label.mean(), 1),
                "length (median nt)": int(c.length.median()),
                "GC label 0": round(c.gc[c.label == 0].mean(), 3),
                "GC label 1": round(c.gc[c.label == 1].mean(), 3),
            }
        )
pd.DataFrame(rows)

# %% [markdown]
# ### Quality checks (QC)
#
# WP1 of the hackathon checks every dataset for shortcuts.
# A shortcut is a sequence property that predicts the label without any biology.
# The WP1 results (key `wp1_qc` of `config.toml`) do not cover these synthetic datasets.
# We therefore run the same idea here: a probe that sees only one property.
# A property-only AUROC far above 0.5 is a shortcut that any model can use.

# %%
fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for k, ds in enumerate(DATASETS):
    c = pd.concat(covs[ds].values())
    for j, col in enumerate(["gc", "length"]):
        ax = axes[2 * k + j]
        for lab, colour in ((0, "#43b0d0"), (1, "#cf385b")):
            ax.hist(c[col][c.label == lab], bins=40, alpha=0.5, color=colour, label=f"label {lab}")
        r = P.covariate_baseline(covs[ds], [col], "binary")
        ax.set_title(f"{ds}: {col}\n{col}-only probe, test AUROC = {r['test']:.3f}")
        ax.set_xlabel(col)
        ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# **What to look for.**
# In `planted_gc`, the GC histograms of the two labels are shifted, and a GC-only probe reaches a high AUROC.
# In `planted_gc_matched`, the histograms overlap and the GC-only AUROC is near 0.5.
# Length does not separate the labels in either dataset.

# %% [markdown]
# ### Load the precomputed embeddings
#
# `data.pooled` returns one pooled vector per sequence and layer.
# The rows are in the order of the covariate table, so row k of `X` is sequence k.

# %%
z = data.pooled(MODEL, data.trained(MODEL), COLLECTION, "planted_gc", "train")
print("ids:", z["id"][:2], "...")
print("layers:", z["layer"])
print("X shape (sequences, layers, dimensions):", z["X"].shape)
assert (z["id"] == covs["planted_gc"]["train"]["id"].to_numpy()).all()

# %% [markdown]
# ## Analysis
#
# ### 1. PCA and UMAP maps: label or GC?
#
# **Why.**
# A 2D map is often the first plot of an embedding.
# In `planted_gc`, the label and GC content change together.
# A map that separates the labels can therefore show GC content and nothing else.
# We need to know which property each map axis follows, and whether the controls give the same picture.
#
# **How.**
# PCA (principal component analysis) rotates the vectors so that the first axis holds the most variance.
# PCA is linear, so distances on the map keep a meaning.
# UMAP is a non-linear method that keeps near neighbours together.
# UMAP clusters can look clear even when the separation is weak, and UMAP distances between clusters have no meaning.
#
# We draw both maps for the main model, its untrained twin and the k-mer control.
# We colour each map by the label and by GC content.
# The title gives the Spearman correlation (rho) of the colour with each map axis.
# A rho near ±1 means that the axis follows that property.

# %%
ds = "planted_gc"
c_all = pd.concat(covs[ds].values(), ignore_index=True)
maps, map_layer = {}, {}
for name, model, tag in [ENTRIES[0], ENTRIES[1], ENTRIES[2]]:
    z = [data.pooled(model, tag, COLLECTION, ds, s) for s in P.SPLITS]
    X = np.concatenate([zz["X"] for zz in z])
    li = P.layer_index(z[0]["layer"], LAYER)
    lname = z[0]["layer"][li]
    Y, var = P.pca_2d(X[:, li])
    maps[f"{name} {lname}: PCA ({100 * var[0]:.0f}%, {100 * var[1]:.0f}% var.)"] = Y
    maps[f"{name} {lname}: UMAP"] = P.umap_2d(X[:, li], seed=SEED)
    map_layer[name] = X[:, li]
fig = P.map_grid(
    maps,
    {"label (1 = motif)": c_all.label.to_numpy(), "GC content": c_all.gc.to_numpy()},
    {"label (1 = motif)": "binary"},
    panel_size=3.0,
)
fig.suptitle(f"{ds}: all splits, n = {len(c_all):,}; red = motif, blue = no motif", y=1.01)

# %% [markdown]
# **What to look for.**
# Check which property each PCA axis follows (the rho values in the titles).
# The label correlates with the GC axis, because GC content differs by label.
# Compare the maps of the untrained twin and of the k-mer control with the map of the trained model.
# A map that "separates" the labels does not show that the model learned the motif.
#
# UMAP can mislead in a second way: its picture depends on its settings.
# The next cell draws the same vectors of the trained model with three values of `n_neighbors` and two seeds.

# %%
name = ENTRIES[1][0]
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
for ax, (nn, seed) in zip(axes, [(5, 0), (15, 0), (50, 0), (15, 1)]):
    Y = P.umap_2d(map_layer[name], seed=seed, n_neighbors=nn)
    P.scatter(
        ax,
        Y,
        c_all.gc.to_numpy(),
        f"n_neighbors = {nn}, seed = {seed}\nGC rho axis1 {P.spearman(c_all.gc, Y[:, 0]):+.2f}",
        label="GC",
    )
fig.suptitle(f"{name}, {ds}: one set of vectors, four UMAP settings (colour = GC content)", y=1.03)
fig.tight_layout()

# %% [markdown]
# **What to look for.**
# The large shape stays, but small islands appear, move or go away.
# Do not give a meaning to such islands before a probe or a table confirms them.
#
# **Pitfalls.**
#
# - Cluster sizes, gaps and shapes in UMAP depend on the settings.
# - A colour gradient on a map is a correlation, and a correlation with a confounder looks the same.
# - A map shows only 2 of the many directions in the vector.
#   A probe tests all directions at once and gives a number.

# %% [markdown]
# ### 2. Linear probes per layer: where is the motif?
#
# **Why.**
# A map shows two directions and gives no number.
# A probe uses all directions of the vector and gives a score that we can compare between models and layers.
# A score alone says little: GC content already predicts the label in `planted_gc`.
# We therefore compare every model with its untrained twin and with the k-mer control, on both datasets.
#
# **How.**
# A probe is a ridge regression from the vector to the target.
# Ridge regression is linear regression with a penalty on large weights.
# The validation split chooses the strength of that penalty (alpha).
# For the binary label, the ridge model predicts 0 or 1 and we score the ranking with AUROC.
# For GC content, we score R².
#
# We fit one probe per layer.
# The layer with the best validation score is the chosen layer.
# We report the test score of the chosen layer only.

# %%
targets = {"label": ("binary", "label"), "GC content": ("continuous", "gc")}
per, chosen = {}, {}
for ds in DATASETS:
    per[ds], chosen[ds], _ = P.layer_scan(ENTRIES, COLLECTION, ds, targets)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (ds, tg) in zip(
    axes, [("planted_gc", "label"), ("planted_gc_matched", "label"), ("planted_gc", "GC content")]
):
    P.plot_layer_curves(per[ds], tg, ax, COLOURS)
    ax.set_title(f"{ds}: probe for {tg}\n(open circle = layer chosen on validation, dotted = k-mer)")
axes[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()

# %%
tab = pd.concat([chosen[ds].assign(dataset=ds) for ds in DATASETS])
tab["test (95% interval)"] = [
    f"{t:.3f} [{lo:.3f}, {hi:.3f}]" for t, lo, hi in zip(tab.test, tab.ci_low, tab.ci_high)
]
tab[["dataset", "target", "name", "layer", "metric", "val", "test (95% interval)"]].round(3)

# %% [markdown]
# **What to look for.**
#
# - GC content: R² is close to 1 for every vector, the untrained twins included.
#   A high GC R² shows nothing about training.
# - Label on `planted_gc`: GC content alone gives a high AUROC (see QC), so every vector can score well.
# - Label on `planted_gc_matched`: the GC shortcut is gone.
#   Compare the trained model with its untrained twin and with the k-mer control here.
#   The k-mer control counts 4-mers, and the motif UGCAUG contains three of them.
#   A trained model must beat this control to show that training adds something.
#
# **Pitfalls.**
# A probe score shows that the information can be read from the vector with a linear model.
# It does not show that the model uses this information.

# %% [markdown]
# ### 3. Remove GC content from the vectors, then probe the label again
#
# **Why.**
# On `planted_gc`, part of every label score comes from GC content.
# Here we can change the data (`planted_gc_matched`), but on most real datasets we cannot.
# The other option is to remove GC content from the vectors and probe the label again.
# What stays after the removal is information beyond GC content.
#
# **How.**
# We use two methods.
# Both are fitted on the train split and applied to all splits.
#
# - **Residualising**: for every dimension, we subtract the part that a linear function of GC content predicts.
# - **LEACE** (least-squares concept erasure, Belrose et al. 2023): it removes the GC direction
#   with the smallest possible change of the vectors.
#   After LEACE, no linear probe can predict GC content better than a constant on the train split.
#
# For each vector, we use the layer that the label probe chose on validation.
# We check that the removal worked: the GC probe on the new vectors must give an R² near 0.

# %%
rows = []
for ds in DATASETS:
    _, _, kept = P.layer_scan(
        ENTRIES,
        COLLECTION,
        ds,
        {"label": ("binary", "label")},
        keep={e[0]: "chosen" for e in ENTRIES},
    )
    y = {s: covs[ds][s].label.to_numpy(float) for s in P.SPLITS}
    g = {s: covs[ds][s].gc.to_numpy(float) for s in P.SPLITS}
    G = {s: g[s][:, None] for s in P.SPLITS}
    for name, Xk in kept.items():
        X1 = {s: Xk[s] for s in P.SPLITS}
        for method, Xm in (
            ("original", X1),
            ("GC residualised", P.residualise(X1, G)),
            ("GC erased (LEACE)", P.leace_erase(X1, G)),
        ):
            r = P.probe_at("binary", Xm, y)
            rg = P.probe_at("continuous", Xm, g, ci=False)
            rows.append(
                {
                    "dataset": ds,
                    "name": name,
                    "layer": Xk["layer"],
                    "vectors": method,
                    "label AUROC (test)": r["test"],
                    "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"],
                    "GC R² (test)": rg["test"],
                }
            )
erase = pd.DataFrame(rows)
erase.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharex=True)
methods = ["original", "GC residualised", "GC erased (LEACE)"]
mcol = dict(zip(methods, ["#1f77b4", "#ff7f0e", "#2ca02c"]))
for ax, ds in zip(axes, DATASETS):
    t = erase[erase.dataset == ds]
    names = list(dict.fromkeys(t.name))
    for k, m in enumerate(methods):
        tm = t[t.vectors == m].set_index("name").loc[names]
        yy = np.arange(len(names)) + (k - 1) * 0.27
        v = tm["label AUROC (test)"]
        ax.barh(
            yy,
            v,
            height=0.27,
            color=mcol[m],
            label=m,
            xerr=np.vstack([v - tm.ci_low, tm.ci_high - v]).clip(0),
        )
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.axvline(0.5, color="grey", lw=1, ls=":")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("label AUROC on test (bars: 95% bootstrap interval)")
    gc_after = t[t.vectors != "original"]["GC R² (test)"].max()
    ax.set_title(
        f"{ds}: label probe before and after GC removal\n"
        f"(GC R² on test after removal: at most {gc_after:.3f})"
    )
axes[0].legend(fontsize=7, loc="lower right")
fig.tight_layout()

# %% [markdown]
# **What to look for.**
#
# - On `planted_gc`, compare the bars of each vector before and after GC removal.
#   The drop shows how much of the first score came from GC content.
# - The vectors that keep a high AUROC after GC removal contain motif information beyond GC content.
# - On `planted_gc_matched`, GC removal changes little, because GC content did not differ by label.
# - Residualising and LEACE give almost the same scores here.
#   With one confounder, both remove the same linear information.
#   LEACE changes the vectors less, which matters when you look at the vectors afterwards.
#
# **Pitfalls.**
# Both methods remove only the *linear* GC signal.
# A non-linear probe can still find GC content, for example through GC squared.

# %% [markdown]
# ## From QC to interpretation
#
# The seven steps below are the same in every demo.
# The hackathon library turns them into functions.
#
# 1. **Describe.** List the data, the splits and the properties that differ by label.
#    Here GC content differs by label in `planted_gc` and not in `planted_gc_matched` (section Data).
# 2. **Baseline.** Fit a covariate-only model on these properties; its test score is the bar that every embedding must beat.
#    Here the GC-only probe reaches a high AUROC on `planted_gc` (QC cell).
# 3. **Controls.** Run the same analysis on the untrained twin and on the k-mer control.
#    Here every map and probe shows the twins of RNA-FM and structRFM and the 1- to 4-mer frequencies next to the trained models.
# 4. **Select on validation, test once.** Choose the layer and the ridge strength on the validation split, then score the test split once.
#    Here section 2 reports only the test score of the chosen layer.
# 5. **Interpret.** Use maps to find what the main axes follow, and probes to measure it.
#    Here section 1 colours every map by GC content as well as by the label, and section 2 measures both.
# 6. **Remove or stratify the confounder.** Change the data if you can, and remove the confounder from the vectors if you cannot.
#    Here `planted_gc_matched` removes GC from the data, and section 3 removes it from the vectors (residualising, LEACE, fitted on train).
# 7. **Report per group.** Give each score with its interval, for each group of the data.
#    Here every test score has a 95% bootstrap interval, separately for `planted_gc` and `planted_gc_matched`.

# %% [markdown]
# ## Takeaways
#
# With the default parameters (RNA-FM, structRFM, k-mer control):
#
# - On `planted_gc`, GC content alone gives a test AUROC of 0.83.
#   The untrained twins reach the same 0.83, from GC content only.
# - After GC removal (matched data or erasure), trained RNA-FM and structRFM keep an AUROC of 0.61-0.74.
#   The twins fall to chance, and the 4-mer control stays higher than both.
# - The first PCA axis of the k-mer control and of the untrained twin follows GC content (|rho| of 0.99-1.00).
#   Use maps to find confounders, and use probes to measure them.

# %% [markdown]
# ## Try it yourself
#
# 1. Other model: set `MODEL = "utrlm"` or `MODEL = "ribonanzanet"` and run all cells again.
# 2. Other layer: set `LAYER = "stem"` and compare the maps with the last layer.
# 3. Other dataset: open demo 02 (BEACON MRL) and erase length and GC content together there (a matrix `G` with two columns).

# %%
logger.info("notebook run time: %.0f s", time.time() - t_start)
