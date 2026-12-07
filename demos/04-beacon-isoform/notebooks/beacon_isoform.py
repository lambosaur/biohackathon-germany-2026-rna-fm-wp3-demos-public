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
# # Demo 04 · BEACON Isoform: the reporter library as a confounder
#
# This demo predicts the use of a polyadenylation site from 186-nt sequences that come from several reporter libraries.
# It shows how a group in the metadata (here the library) can explain most of a probe score, and how to score a model within groups.
# Run time: about 1 to 2 minutes on a laptop CPU.

# %% [markdown]
# ## Why this demo
#
# Most mRNAs can end at more than one polyadenylation site.
# The choice of site decides which isoform (version) of the mRNA the cell makes.
# This dataset gives, for each 186-nt sequence, the fraction of mRNAs that end at the proximal (first) site.
# The sequences come from several reporter libraries.
# Each library has its own fixed backbone and its own typical label.
# A model that only recognises the backbone can then predict the label well without reading the part that varies.
# We measure how much of each score comes from the library, and what remains inside a library.
#
# Terms (demo 01 defines embedding, layer, probe, untrained twin, k-mer control, covariate-only model, LEACE and R²):
#
# - **Library**: a set of designed sequences that share a backbone and differ in random parts.
# - **PAS hexamer**: the polyadenylation signal AAUAAA, or its common variant AUUAAA.
# - **Within-library score**: the score of a probe after we remove the mean label of each library.
# - **eta²**: the fraction of the variance of a value that the group means explain (0 = none, 1 = all).
#
# Questions:
#
# 1. How much of the label does the library alone explain?
# 2. Do the PCA axes of the embeddings follow the library?
# 3. What remains of each probe within a library?

# %% [markdown]
# ## Setup

# %% [markdown]
# ### Imports

# %%
import logging
import time

import matplotlib.pyplot as plt
import pandas as pd

from wp3demo import config, data, pooled as P, qc

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% [markdown]
# ### Parameters
#
# `MODEL` and `LAYER` set the PCA maps.
# `MODELS` are the models of the probe comparison; each one comes with its untrained twin.

# %%
MODEL = "rnafm"  # model of the maps
MODELS = ["rnafm", "orthrus_4track"]  # each with its untrained twin
LAYER = "last"
COLLECTION, DATASET = "BEACON", "Isoform"
N_MAP = 3000
SEED = 0

# %% [markdown]
# ### Initialization

# %%
P.setup_style()
print(config.summary())
t_start = time.time()
ENTRIES = [("k-mer", "kmer", "k1-4")]
for m in MODELS:
    ENTRIES += [(m, m, data.trained(m)), (f"{m} untrained", m, data.RANDOM)]
COLOURS = P.make_categorical_palette([e[0] for e in ENTRIES], "tab10")


def pas_features(cov: pd.DataFrame | None, seq: pd.Series) -> pd.DataFrame:
    """Counts of the two main polyadenylation signals in the sequence."""
    s = seq.str.upper().str.replace("U", "T")
    return pd.DataFrame(
        {
            "pas_aataaa": s.str.count("AATAAA").to_numpy(),
            "pas_attaaa": s.str.count("ATTAAA").to_numpy(),
        }
    )


logger.info("entries: %s", [e[0] for e in ENTRIES])

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# Bogard et al. (2019) measured polyadenylation of designed 3' UTR sequences in human cells (the APARENT study).
# BEACON took 186-nt sequences and the proximal isoform fraction (0-1) as the label.
# The column `library` names the reporter library of each sequence.

# %%
covs = {
    s: pd.concat(
        [
            data.covariates(COLLECTION, DATASET, s),
            pas_features(None, data.sequences(COLLECTION, DATASET, s)["sequence"]),
        ],
        axis=1,
    )
    for s in P.SPLITS
}
c = pd.concat(covs.values(), ignore_index=True)
LIBS = sorted(c.library.unique())
tab = c.groupby(["library", "split"]).size().unstack(fill_value=0)[list(P.SPLITS)]
tab["label mean"] = c.groupby("library").label.mean().round(3)
tab["GC mean"] = c.groupby("library").gc.mean().round(3)
print(f"sequences: {len(c):,}; length {c.length.min()}-{c.length.max()} nt; libraries: {len(LIBS)}")
tab.sort_values("label mean")

# %% [markdown]
# **What to look for.** Every library appears in every split, and the mean label differs strongly between libraries.
# GC content also differs between libraries.
# A model can therefore score well by recognising the library backbone.

# %% [markdown]
# ### Quality checks (QC)
#
# WP1 publishes simple QC checks for each dataset (demo 02 explains them).
# The next cell shows the checks of the train split.

# %%
wp1 = qc.class_qc(COLLECTION, DATASET, "train")
display(wp1[["flag", "au_roc"]].round(3))  # noqa: F821

# %% [markdown]
# **What to look for.** WP1 flags GC content (`Warning`) and nucleotide content (`Fail`) for this dataset.
# The table above shows that GC content differs between libraries, and the label does too.
# The next plots compare the label with the library, GC content and the AAUAAA count.
# Then we fit three covariate-only models: the library alone, GC and PAS counts, and both together.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
order = tab.sort_values("label mean").index
axes[0].boxplot([c.label[c.library == lib] for lib in order], showfliers=False)
axes[0].set_xticks(range(1, len(order) + 1), order, rotation=60, ha="right", fontsize=6)
axes[0].set_ylabel("proximal isoform fraction")
axes[0].set_title(f"Label by library: eta² = {P.eta2(c.library, c.label):.2f}")
axes[1].hexbin(c.gc, c.label, gridsize=35, mincnt=1, cmap="viridis")
axes[1].set_xlabel("GC content")
axes[1].set_title(f"Label vs GC: Spearman rho = {P.spearman(c.gc, c.label):+.2f}")
groups = sorted(c.pas_aataaa.unique())
axes[2].boxplot([c.label[c.pas_aataaa == g] for g in groups], showfliers=False)
axes[2].set_xticks(range(1, len(groups) + 1), [str(g) for g in groups])
axes[2].set_xlabel("AAUAAA count")
axes[2].set_title(f"Label by AAUAAA count: rho = {P.spearman(c.pas_aataaa, c.label):+.2f}")
fig.tight_layout()

# %%
for s in P.SPLITS:
    covs[s][[f"lib_{x}" for x in LIBS]] = P.one_hot(covs[s].library, LIBS)
LIBCOLS = [f"lib_{x}" for x in LIBS]
SEQCOLS = ["gc", "pas_aataaa", "pas_attaaa"]
base = pd.DataFrame(
    [
        {**P.covariate_baseline(covs, cols, "continuous"), "name": name}
        for name, cols in [
            ("library only", LIBCOLS),
            ("GC + PAS counts", SEQCOLS),
            ("library + GC + PAS counts", LIBCOLS + SEQCOLS),
        ]
    ]
)
base[["name", "val", "test", "ci_low", "ci_high"]].round(3)

# %% [markdown]
# **What to look for.** The library alone explains a large part of the label (test R²).
# An embedding probe must beat this number before it tells us anything about the sequence.

# %% [markdown]
# ### Load the precomputed embeddings
#
# `data.pooled` returns one vector per sequence and layer, in the row order of the covariate table (see demo 01).

# %%
z = data.pooled(MODEL, data.trained(MODEL), COLLECTION, DATASET, "test")
print("layers:", z["layer"], "\nX shape:", z["X"].shape)
assert (z["id"] == covs["test"]["id"].to_numpy()).all()

# %% [markdown]
# ## Analysis
#
# ### 1. PCA maps: do the axes follow the library?
#
# **Why.** If the main axes of the vectors separate the libraries, a pattern of the label on the map can come from the library alone.
#
# **How.** We take a random subset of the test split (`N_MAP` sequences, fixed seed) and draw PCA maps for `MODEL` and the k-mer control.
# We colour each map by the label, the library, GC content and the AAUAAA count.
# For the library, the title gives eta²: the fraction of the variance of each axis that the library means explain.

# %%
keep = P.subsample_ids(len(covs["test"]), N_MAP, SEED)
ct = covs["test"].iloc[keep].reset_index(drop=True)
maps = {}
for name, model, tag in [e for e in ENTRIES if e[1] in (MODEL, "kmer")]:
    zz = data.pooled(model, tag, COLLECTION, DATASET, "test")
    li = P.layer_index(zz["layer"], LAYER)
    Y, var = P.pca_2d(zz["X"][keep, li])
    maps[f"{name} {zz['layer'][li]}: PCA ({100 * var[0]:.0f}%, {100 * var[1]:.0f}% var.)"] = Y
colours = {
    "label": ct.label.to_numpy(),
    "library": ct.library.to_numpy(),
    "GC": ct.gc.to_numpy(),
    "AAUAAA count": ct.pas_aataaa.to_numpy(),
}
fig = P.map_grid(maps, colours, {"library": "category"}, panel_size=2.8)
fig.suptitle(
    f"Isoform test split, {len(keep):,} random sequences: PCA coloured by label and confounders",
    y=1.02,
)

# %% [markdown]
# **What to look for.** Groups of one colour in the library column mean that the vectors separate the libraries.
# Compare eta² of the library with rho of the label on the same axis.

# %% [markdown]
# ### 2. Probes per layer: overall and within a library
#
# **Why.** An overall R² mixes two parts.
# One part is the difference between libraries, which the backbone gives away.
# The other part is the difference inside a library, which depends on the random sequence.
# Only the second part shows that a model reads the sequence.
#
# **How.** The overall probe predicts the label.
# The within-library probe predicts the label minus the mean label of its library, with the library means from the train split.
# For each target, the validation split chooses the ridge strength and the layer.
# The grey line is the library-only model (overall) and the GC + PAS counts model (within library).

# %%
lib_mean = covs["train"].groupby("library").label.mean()
for s in P.SPLITS:
    covs[s]["label_within"] = covs[s].label - covs[s].library.map(lib_mean)


def add_within(cov: pd.DataFrame, seq: pd.Series) -> pd.DataFrame:
    out = pas_features(cov, seq)
    out["label_within"] = (cov.label - cov.library.map(lib_mean)).to_numpy()
    return out


targets = {"label": ("continuous", "label"), "label within library": ("continuous", "label_within")}
per, chosen, kept = P.layer_scan(
    ENTRIES, COLLECTION, DATASET, targets, extra=add_within, keep={e[0]: "chosen" for e in ENTRIES}
)
cov_within = P.covariate_baseline(covs, SEQCOLS, "continuous", target="label_within")
logger.info("probes done after %.0f s", time.time() - t_start)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, tg, line in (
    (axes[0], "label", base.iloc[0].test),
    (axes[1], "label within library", cov_within["test"]),
):
    t = chosen[chosen.target == tg].copy()
    t["label_txt"] = [f"{n} ({l})" for n, l in zip(t.name, t.layer)]
    P.bar_compare(ax, t, label="label_txt")
    for patch, n in zip(ax.patches, t.name):
        patch.set_color(COLOURS[n])
    ax.axvline(line, color="grey", ls="--", lw=1)
    ax.set_xlabel("test R² at the layer chosen on validation")
axes[0].set_title(f"Overall label (grey dashed = library only, R² {base.iloc[0].test:.3f})")
axes[1].set_title(
    f"Label within library (grey dashed = GC + PAS counts, R² {cov_within['test']:.3f})"
)
fig.tight_layout()
chosen.pivot(index="name", columns="target", values="test").loc[[e[0] for e in ENTRIES]].round(3)

# %% [markdown]
# **What to look for.**
#
# - Overall: compare each bar with the library-only line.
# - Within library: the scores are lower, because the easy part (the library mean) is gone.
#   What remains is the part of the label that depends on the random sequence inside each library.
# - Compare the trained models with their twins in the within-library panel.
#
# **Pitfalls.** Trained Orthrus holds values of about 1e10 to 1e11 in `body_1` to `body_5`, and `body_2` to `body_5` are identical to float32 precision.
# `stem`, `body_6` and the untrained twin are normal, and the cause is not known (see demo 02).
# Do not draw conclusions about Orthrus from `body_1` to `body_5`.

# %% [markdown]
# ### 3. Remove or stratify the library: erasure and per-library scores
#
# **Why.** The within-library target changes the question.
# Two other routes keep the original label and take the library out: erase the library from the vectors, or score inside each library.
#
# **How.** LEACE (see demo 01) removes the linear information of the library indicators from the vectors, fitted on train.
# We then probe the overall label again.
# We also score the overall probe inside each library, which gives one R² per library.

# %%
L1 = {s: P.covariate_matrix(covs[s], LIBCOLS) for s in P.SPLITS}
y = {s: covs[s].label.to_numpy(float) for s in P.SPLITS}
rows, per_lib = [], []
for name, Xk in kept.items():
    X1 = {s: Xk[s] for s in P.SPLITS}
    r0 = P.probe_at("continuous", X1, y)
    r1 = P.probe_at("continuous", P.leace_erase(X1, L1), y)
    rows.append(
        {
            "name": name,
            "layer": Xk["layer"],
            "original": r0["test"],
            "library erased (LEACE)": r1["test"],
        }
    )
    for lib in LIBS:
        m = (covs["test"].library == lib).to_numpy()
        per_lib.append(
            {
                "name": name,
                "library": lib,
                "R² in library": P.score("continuous", y["test"][m], r0["pred_test"][m]),
            }
        )
pd.DataFrame(rows).round(3)

# %%
pl = pd.DataFrame(per_lib).pivot(index="library", columns="name", values="R² in library")[
    [e[0] for e in ENTRIES]
]
fig, ax = plt.subplots(figsize=(8, 3.8))
im = ax.imshow(pl.to_numpy(), cmap="viridis", vmin=min(0, pl.min().min()), vmax=1, aspect="auto")
ax.set_xticks(range(pl.shape[1]), pl.columns, rotation=30, ha="right")
ax.set_yticks(
    range(pl.shape[0]),
    [f"{lib} (n = {(covs['test'].library == lib).sum():,})" for lib in pl.index],
    fontsize=7,
)
for i in range(pl.shape[0]):
    for j in range(pl.shape[1]):
        ax.text(j, i, f"{pl.iat[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
fig.colorbar(im, ax=ax, fraction=0.03)
ax.set_title("Test R² of the overall probe inside each library (layer chosen on validation)")
fig.tight_layout()

# %% [markdown]
# **What to look for.** The per-library R² values are lower than the overall R².
# The overall R² adds the easy differences between libraries to the hard differences inside them.
# A model can be useful in one library and useless in another.
#
# **Pitfalls.** A per-library R² can be negative: the probe then predicts a wrong mean for that library.
# LEACE removes only the linear information of the library indicators; a non-linear probe can still find the library.

# %% [markdown]
# ## From QC to interpretation
#
# The seven steps of demo 01 (planted_gc), applied to this dataset:
#
# 1. **Describe.** The table per library shows that the label and GC content differ between libraries (data section).
#    WP1 flags GC content and nucleotide content.
# 2. **Baseline.** The library-only model sets the bar for the overall probe, and the GC + PAS counts model sets it within libraries.
# 3. **Controls.** RNA-FM and Orthrus come with their untrained twins, and every step also runs on the k-mer control.
# 4. **Select on validation, test once.** The validation split chooses the ridge strength and the layer of every probe (section 2).
# 5. **Interpret.** PCA maps coloured by library (section 1), and probes overall and within libraries (section 2).
# 6. **Remove or stratify the confounder.** The within-library target (section 2) and LEACE erasure of the library indicators (section 3).
#    For a stricter test, hold out whole libraries: train on some libraries and test on the others (not done here).
# 7. **Report per group.** One R² per library (section 3), with the number of test sequences in each library.

# %% [markdown]
# ## Takeaways
#
# With the default parameters:
#
# - The library alone explains a test R² of 0.55, and the first PCA axes of every vector separate the libraries (eta² 0.74-0.98).
# - Trained RNA-FM (R² 0.66) beats the library-only model, but its untrained twin scores as high, overall (0.67) and within libraries (0.24 against 0.22).
# - Within libraries, the k-mer control (0.04) and Orthrus (0.01) explain almost nothing.
#   The remaining RNA-FM signal thus points to its architecture (for example position information) more than to pretraining.

# %% [markdown]
# ## Try it yourself
#
# 1. Other model: add `"structrfm"` or `"utrlm"` to `MODELS`.
# 2. Other layer: set `LAYER = "stem"` and compare eta² of the library with the last layer.
# 3. Other dataset: open demo 02 (BEACON MRL).
#    Use the uAUG count (0, 1, 2 or more) as the group, and score the probes within each group.

# %%
logger.info("notebook run time: %.0f s", time.time() - t_start)
