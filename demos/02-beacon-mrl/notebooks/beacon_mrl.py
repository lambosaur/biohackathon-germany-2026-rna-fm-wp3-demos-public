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
# # Demo 02 · BEACON MRL: what models read from short 5'UTRs
#
# This demo asks what frozen RNA models know about translation, measured as mean ribosome load (MRL) of short 5'UTRs.
# Simple 5'UTR rules, such as the number of upstream AUGs, already predict much of MRL.
# We measure what the embeddings add to these rules.
#
# Run time: about 2 minutes on a laptop CPU.

# %% [markdown]
# ## Why this demo
#
# Mean ribosome load (MRL) is the mean number of ribosomes on one mRNA molecule.
# A high MRL means that the mRNA is translated well.
# The 5' untranslated region (5'UTR) in front of the start codon controls much of this.
#
# In demo 01 (planted_gc), the confounder was artificial.
# Here the confounders are real biology: an AUG upstream of the start codon lowers MRL.
# A model that only counts AUGs therefore predicts MRL well, without any knowledge of translation beyond that rule.
# Before we credit a model, we must know how far the simple rules go, and compare every probe with them.
#
# Terms (see demo 01 for embedding, layer, probe, untrained twin, k-mer control, covariate, covariate-only model, R²):
#
# - **uAUG**: an AUG codon in the 5'UTR, upstream of the main start codon.
#   Ribosomes can start at a uAUG, which usually lowers translation of the main protein.
# - **Out-of-frame uAUG**: a uAUG whose reading frame differs from the main protein.
# - **Closed uORF**: a uAUG followed by a stop codon in the same frame inside the 5'UTR.
#
# Questions:
#
# 1. Which simple 5'UTR properties predict MRL (the QC confounders)?
# 2. Do PCA maps of the embeddings follow MRL or these properties?
# 3. Does a probe on the embedding beat the covariate-only model?
# 4. What does the embedding know beyond the covariates?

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

from wp3demo import config, data, pooled as P, qc

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% [markdown]
# ### Parameters
#
# `MODEL` is the model of the maps.
# `MODELS` are the models of the probe comparison; each one comes with its untrained twin.
# `LAYER` is the layer of the maps: a name such as `"body_3"`, or `"last"`.

# %%
MODEL = "utrlm"  # UTR-LM: trained on 5'UTRs
MODELS = ["utrlm", "rnafm", "orthrus_4track"]
LAYER = "last"
COLLECTION, DATASET = "BEACON", "MeanRibosomeLoading"
N_MAP = 3000  # rows of the test split shown on the maps (random subset, fixed seed)
SEED = 0
COVARIATES = ["length", "gc", "uaug", "uaug_outframe", "uorf"]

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


def utr_covariates(cov: pd.DataFrame | None, seq: pd.Series) -> pd.DataFrame:
    """5'UTR features from the sequence: here the whole sequence is the 5'UTR."""
    return P.utr_features(seq).drop(columns=["utr_length", "utr_gc"])


logger.info("entries: %s", [e[0] for e in ENTRIES])

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# Sample et al. (2019) put random 5'UTRs in front of a reporter gene (eGFP) and measured MRL by polysome profiling.
# BEACON took the 25-100 nt 5'UTRs and their MRL.
# The label is the MRL scaled to mean 0 and standard deviation 1.
# The sequence is the 5'UTR only; the start codon of eGFP follows its last nucleotide.

# %%
covs = {
    s: pd.concat(
        [
            data.covariates(COLLECTION, DATASET, s),
            utr_covariates(None, data.sequences(COLLECTION, DATASET, s)["sequence"]),
        ],
        axis=1,
    )
    for s in P.SPLITS
}
pd.DataFrame(
    [
        {
            "split": s,
            "sequences": f"{len(c):,}",
            "length (nt)": f"{c.length.min()}-{c.length.max()}",
            "MRL mean": round(c.label.mean(), 2),
            "MRL sd": round(c.label.std(), 2),
            "with uAUG (%)": round(100 * c.uaug_any.mean(), 1),
        }
        for s, c in covs.items()
    ]
)

# %% [markdown]
# **What to look for.**
# The test split differs from the train and validation splits.
# Its MRL mean is higher, and only 28% of its 5'UTRs carry a uAUG, against 54% in train.
# A probe that relies on the uAUG rule therefore meets a different mix of sequences on test.
# QC must compare the splits, not only the labels.

# %% [markdown]
# ### Quality checks (QC)
#
# WP1 runs QC checks on every dataset of genomic-benchmarks-data and publishes the results on Zenodo (doi 10.5281/zenodo.23324188).
# Each check trains a simple classifier on one property and reports how well it separates the label groups (AUROC).
# A flag of `Warning` means that the property alone separates the groups well.
# The next cell reads the WP1 results for the train split from the local copy (key `wp1_qc` of `config.toml`).

# %%
wp1 = qc.class_qc(COLLECTION, DATASET, "train")
display(wp1[["flag", "au_roc"]].round(3))  # noqa: F821

# %% [markdown]
# The WP1 check flags dinucleotide content.
# MRL depends on 5'UTR rules that these checks do not test, such as uAUGs.
# We therefore compute the 5'UTR features ourselves and plot MRL against each one.

# %%
c = pd.concat(covs.values(), ignore_index=True)
fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
for ax, col in zip(axes, COVARIATES):
    rho = P.spearman(c[col], c.label)
    if c[col].nunique() <= 8:
        groups = sorted(c[col].unique())
        ax.boxplot([c.label[c[col] == g] for g in groups], showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1), [str(int(g)) for g in groups])
        ax.set_title(
            f"MRL by {col}\nSpearman rho = {rho:+.2f}, n per box: "
            f"{min((c[col] == g).sum() for g in groups):,}-{max((c[col] == g).sum() for g in groups):,}"
        )
    else:
        ax.hexbin(c[col], c.label, gridsize=35, mincnt=1, cmap="viridis")
        ax.set_title(f"MRL vs {col}\nSpearman rho = {rho:+.2f}")
    ax.set_xlabel(col)
    ax.set_ylabel("MRL (scaled)")
fig.tight_layout()

# %% [markdown]
# **What to look for.**
# MRL falls with the number of uAUGs, out-of-frame uAUGs and closed uORFs.
# Length and GC content alone show almost no monotonic link (rho close to 0).
# The uAUG effects are biology: the scanning ribosome meets the uAUG first.
# For interpretation they are also confounders: a model that only counts AUGs already predicts MRL.
#
# The next cell measures how much MRL the covariates explain together.
# Its last row (all five covariates) is the covariate-only model that every embedding must beat.

# %%
base = []
for cols in [["length"], ["gc"], ["uaug"], ["uaug", "uaug_outframe", "uorf"], COVARIATES]:
    base.append(P.covariate_baseline(covs, cols, "continuous"))
base = pd.DataFrame(base)
base[["name", "val", "test", "ci_low", "ci_high"]].round(3)

# %% [markdown]
# ### Load the precomputed embeddings

# %%
z = data.pooled(MODEL, data.trained(MODEL), COLLECTION, DATASET, "test")
print("layers:", z["layer"])
print("X shape (sequences, layers, dimensions):", z["X"].shape)
assert (z["id"] == covs["test"]["id"].to_numpy()).all()

# %% [markdown]
# ## Analysis
#
# ### 1. PCA maps: MRL or the confounders?
#
# **Why.**
# The largest directions of variance in the vectors can follow composition (length, GC content) and not MRL.
# A map coloured only by MRL hides this.
# We colour the same map by MRL and by each covariate, and compare the trained model with the k-mer control.
#
# **How.**
# PCA shows the directions of largest variance in the vectors.
# The title of each panel gives the Spearman correlation (rho) of the colour with each axis.
# We use a random subset of the test split (`N_MAP` sequences, fixed seed) to keep the plot readable.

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
    "MRL": ct.label.to_numpy(),
    "length": ct.length.to_numpy(),
    "GC": ct.gc.to_numpy(),
    "uAUG count": ct.uaug.to_numpy(),
    "out-of-frame uAUG": ct.uaug_outframe.to_numpy(),
}
fig = P.map_grid(maps, colours, panel_size=2.6)
fig.suptitle(
    f"BEACON MRL test split, {len(keep):,} random sequences: PCA coloured by label and covariates",
    y=1.02,
)

# %% [markdown]
# **What to look for.**
# Compare the rho values of MRL with those of the covariates in the same row.
# If the axes follow GC content or length much more than MRL, the largest structure in the vectors is composition.
#
# Two axes are only part of the picture.
# The next cell gives the correlation of each of the first 10 principal components with each property.

# %%
fig, axes = plt.subplots(1, len(maps), figsize=(5.2 * len(maps), 3.2))
for ax, (name, model, tag) in zip(
    np.atleast_1d(axes), [e for e in ENTRIES if e[1] in (MODEL, "kmer")]
):
    zz = data.pooled(model, tag, COLLECTION, DATASET, "test")
    li = P.layer_index(zz["layer"], LAYER)
    pca, S = P.pca_fit(zz["X"][keep, li], 10, SEED)
    R = pd.DataFrame(
        {k: [P.spearman(v, S[:, j]) for j in range(S.shape[1])] for k, v in colours.items()},
        index=[
            f"PC{j + 1} ({100 * pca.explained_variance_ratio_[j]:.0f}%)" for j in range(S.shape[1])
        ],
    )
    im = ax.imshow(R.T.to_numpy(), cmap="PiYG", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(R)), R.index, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(R.shape[1]), R.columns)
    ax.set_title(
        f"{name} {zz['layer'][li]}: Spearman rho of PCs with each property\n"
        f"max |rho| MRL = {R['MRL'].abs().max():.2f}, GC = {R['GC'].abs().max():.2f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout()

# %% [markdown]
# **Pitfalls.**
# A weak link of MRL with the first principal components does not mean that the vectors do not contain MRL.
# MRL can sit in a direction with little variance.
# A probe searches all directions; the next section uses one.

# %% [markdown]
# ### 2. Probes per layer: do embeddings beat the covariate-only model?
#
# **Why.**
# A probe that predicts MRL well is only interesting if it beats the five covariates.
# A probe can also tell us what the vectors encode: if the vectors contain the uAUG count, the probe can use the uAUG rule.
# We therefore probe each covariate as well as MRL.
#
# **How.**
# A ridge probe predicts MRL from the vector of one layer.
# The validation split chooses the ridge strength and the layer.
# We report the test R² of the chosen layer, with a 95% bootstrap interval.
# The same probe also predicts each covariate.

# %%
targets = {
    "MRL": ("continuous", "label"),
    "length": ("continuous", "length"),
    "GC": ("continuous", "gc"),
    "uAUG count": ("continuous", "uaug"),
    "out-of-frame uAUG": ("continuous", "uaug_outframe"),
}
per, chosen, kept = P.layer_scan(
    ENTRIES,
    COLLECTION,
    DATASET,
    targets,
    extra=utr_covariates,
    keep={e[0]: "chosen" for e in ENTRIES},
)
logger.info("probes done after %.0f s", time.time() - t_start)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
P.plot_layer_curves(per, "MRL", axes[0], COLOURS)
axes[0].axhline(base.iloc[-1].val, color="grey", ls="--", lw=1, label="covariates only")
axes[0].set_title(
    "MRL probe per layer (validation R²)\nopen circle = chosen layer, grey dashed = covariates only"
)
axes[0].legend(fontsize=7, ncol=2)
t = pd.concat([base.iloc[[-1]].assign(name="covariates only"), chosen[chosen.target == "MRL"]])
t["name"] = [n if not isinstance(l, str) or not l else f"{n} ({l})" for n, l in zip(t.name, t.layer)]
P.bar_compare(axes[1], t)
for patch, n in zip(axes[1].patches, t.name):
    patch.set_color(
        "grey" if n.startswith("covariates") else COLOURS.get(n.split(" (")[0], "tab:blue")
    )
axes[1].axvline(base.iloc[-1].test, color="grey", ls="--", lw=1)
axes[1].set_xlabel("test R² at the layer chosen on validation")
axes[1].set_title(f"MRL: covariates only = {base.iloc[-1].test:.3f} (grey dashed line)")
fig.tight_layout()

# %%
wide = chosen.pivot(index="name", columns="target", values="test").loc[
    [e[0] for e in ENTRIES], list(targets)
]
wide.round(3)

# %% [markdown]
# **What to look for.**
#
# - Compare each trained model with its untrained twin and with the covariate-only line.
# - The table shows the test R² of each target at its own chosen layer.
#   A high R² for uAUG count means that the vector contains the number of AUGs in a linear form.
# - A vector can contain the covariates well and MRL badly.
#   Mean pooling keeps composition (which words occur), and it loses positions.
#   The frame of a uAUG depends on its position, so pooled vectors lose it.
#
# **Pitfalls.**
# Trained Orthrus has a known issue in `body_1` to `body_5`: values of about 1e10 to 1e11 in all dimensions.
# `body_2` to `body_5` are identical to float32 precision.
# `stem`, `body_6` and the untrained twin are normal.
# We do not know if the cause is the model or the extraction.
# The probe standardises each layer, but float32 rounding at that scale can hide small differences.
# `body_6` (after the final normalisation) is the representation that the Orthrus authors use.
# Check the chosen layer of trained Orthrus in the table, and do not draw conclusions about its layers `body_1` to `body_5`.

# %% [markdown]
# ### 3. Beyond the covariates: what does the embedding add?
#
# **Why.**
# Section 2 compares two scores.
# It does not tell us if the embedding knows something that the covariates do not.
# An embedding can score below the covariates and still add information, or score above them by repeating them.
#
# **How.**
# We use two methods, both fitted on the train split.
#
# - **Residual target**: we subtract the covariate-only prediction from MRL.
#   The residual is the part of MRL that the covariates do not explain.
#   A probe on the residual measures what the vector adds.
# - **Erased vectors**: LEACE removes the linear information of all five covariates from the vectors.
#   We then probe MRL again.
#
# We also fit one probe on the vector and the covariates together.
# All probes use the layer that the MRL probe chose on validation.

# %%
C = {s: P.covariate_matrix(covs[s], COVARIATES) for s in P.SPLITS}
y = {s: covs[s].label.to_numpy(float) for s in P.SPLITS}
y_res = P.residualise_target(y, C)
rows = []
for name, Xk in kept.items():
    X1 = {s: Xk[s] for s in P.SPLITS}
    both = {s: np.hstack([P.standardise(X1["train"], X1[s])[1], C[s]]) for s in P.SPLITS}
    for what, Xm, yy in (
        ("vector -> MRL", X1, y),
        ("vector + covariates -> MRL", both, y),
        ("vector -> MRL residual", X1, y_res),
        ("covariates erased (LEACE) -> MRL", P.leace_erase(X1, C), y),
    ):
        r = P.probe_at("continuous", Xm, yy)
        rows.append(
            {
                "name": name,
                "layer": Xk["layer"],
                "probe": what,
                "test R²": r["test"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
            }
        )
res = pd.DataFrame(rows)
res.pivot(index="name", columns="probe", values="test R²").loc[[e[0] for e in ENTRIES]].round(3)

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
probes = list(dict.fromkeys(res.probe))
names = [e[0] for e in ENTRIES]
w = 0.8 / len(probes)
for k, pr in enumerate(probes):
    t = res[res.probe == pr].set_index("name").loc[names]
    ax.barh(
        np.arange(len(names)) + (k - 1.5) * w,
        t["test R²"],
        height=w,
        label=pr,
        xerr=np.vstack([t["test R²"] - t.ci_low, t.ci_high - t["test R²"]]).clip(0),
    )
ax.set_yticks(np.arange(len(names)), names)
ax.invert_yaxis()
ax.axvline(base.iloc[-1].test, color="grey", ls="--", lw=1)
ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("test R² (bars: 95% bootstrap interval)")
ax.set_title(
    f"MRL beyond the covariates (grey dashed = covariates only, R² {base.iloc[-1].test:.3f})"
)
ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()

# %% [markdown]
# **What to look for.**
#
# - "vector + covariates" above the grey line: the vector adds information to the covariates.
# - "vector -> MRL residual" above 0: the same question, asked on the residual.
# - "covariates erased": how much MRL remains in the vector without the linear covariate signal.
# - Repeat each comparison for the untrained twin.
#   A twin that adds as much as the trained model shows an effect of the architecture, not of training.
#
# **Pitfalls.**
# Erasure and residuals remove only linear effects of the listed covariates.
# The effect of a uAUG depends on its context (for example a Kozak sequence), which no covariate here lists.

# %% [markdown]
# ### 4. Stratify: MRL in 5'UTRs without a uAUG
#
# **Why.**
# The uAUG rule explains much of MRL.
# In 5'UTRs without a uAUG, the rule cannot help.
# A probe that still predicts MRL there must use something else in the vector.
#
# **How.**
# We keep only the sequences without a uAUG, in every split.
# We fit the MRL probe again at the chosen layer of each vector (train split, ridge strength on validation, test once).
# The covariate-only model of this subset uses length and GC content, because the uAUG features are all 0 here.

# %%
rows = []
for name, Xk in kept.items():
    m = {s: covs[s].uaug.to_numpy() == 0 for s in P.SPLITS}
    Xs0 = {s: Xk[s][m[s]] for s in P.SPLITS}
    ys0 = {s: y[s][m[s]] for s in P.SPLITS}
    r = P.probe_at("continuous", Xs0, ys0)
    rows.append(
        {
            "name": name,
            "layer": Xk["layer"],
            "test R² (no uAUG)": r["test"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
        }
    )
covs0 = {s: covs[s][covs[s].uaug == 0].reset_index(drop=True) for s in P.SPLITS}
r0 = P.covariate_baseline(covs0, ["length", "gc"], "continuous")
rows.append(
    {
        "name": "covariates only (length, gc)",
        "layer": "",
        "test R² (no uAUG)": r0["test"],
        "ci_low": r0["ci_low"],
        "ci_high": r0["ci_high"],
    }
)
print(f"sequences without uAUG: train {m['train'].sum():,}, test {m['test'].sum():,}")
pd.DataFrame(rows).round(3)

# %% [markdown]
# **What to look for.**
# Compare each vector with the last row (covariates only: length and GC content).
# A vector above that row predicts MRL in 5'UTRs where the uAUG rule does not apply.
# Compare each trained model with its untrained twin again.
#
# **Pitfalls.**
# The subset has fewer sequences and a different mix of MRL values than the full data.
# Compare the scores inside this table, not with the scores of section 2.

# %% [markdown]
# ## From QC to interpretation
#
# The same seven steps as in demo 01 (planted_gc), applied to BEACON MRL:
#
# 1. **Describe.** The 5'UTRs are 25-100 nt long, and the test split has fewer uAUGs and a higher MRL than the train split.
#    WP1 flags dinucleotide content, and our own 5'UTR covariates (length, GC, uAUG, out-of-frame uAUG, closed uORF) show the uAUG effects (section Data).
# 2. **Baseline.** The covariate-only model on the five covariates is the bar to beat.
#    It is the grey dashed line in sections 2 and 3.
# 3. **Controls.** UTR-LM, RNA-FM and Orthrus each come with their untrained twin, next to the k-mer control.
# 4. **Select on validation, test once.** Every probe chooses its layer and ridge strength on the validation split (sections 2 to 4).
# 5. **Interpret.** PCA maps and principal-component correlations show what the main axes follow (section 1).
#    Probes for MRL and for each covariate show what the vectors encode (section 2).
# 6. **Remove or stratify the confounder.** The residual target, the joint probe and LEACE ask what the vectors add (section 3).
#    The subset without uAUG removes the uAUG rule from the data (section 4).
# 7. **Report per group.** Every test score has a 95% bootstrap interval.
#    The splits are described separately, and the subset without uAUG has its own table.

# %% [markdown]
# ## Takeaways
#
# With the default parameters:
#
# - Five 5'UTR covariates explain more MRL (test R² 0.49) than any frozen pooled embedding.
#   The k-mer control reaches 0.44 and the untrained Orthrus 0.43; trained RNA-FM reaches 0.17 and UTR-LM 0.09.
# - Trained UTR-LM and RNA-FM encode length and GC almost perfectly (R² 0.99-1.00); trained Orthrus encodes length less well (0.78).
#   All three trained models encode the uAUG count poorly (R² 0.20-0.30, k-mer control 0.81).
#   Pooling keeps composition and loses positions.
# - Beyond the covariates, the vectors add little: residual R² is at most 0.13, and MRL R² after LEACE is at most 0.06.
#   The untrained Orthrus adds the most, which is an effect of its architecture.

# %% [markdown]
# ## Try it yourself
#
# 1. Other model: set `MODEL = "rnafm"` for the maps, or add `"structrfm"` to `MODELS`.
# 2. Other layer: set `LAYER = "stem"` and compare the principal-component correlations with the last layer.
# 3. Other dataset: open demo 03 (long mRNA MRL), where the same kind of 5'UTRs sit inside full 830-905 nt mRNAs.

# %%
logger.info("notebook run time: %.0f s", time.time() - t_start)
