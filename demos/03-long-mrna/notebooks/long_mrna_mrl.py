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
# # Demo 03 · Long mRNA MRL: a short variable 5'UTR inside a long mRNA
#
# This demo uses mean ribosome load (MRL) measured on full reporter mRNAs, where only the 5'UTR changes from one sequence to the next.
# It shows how the input length of a model and mean pooling can act as a bias, and how to test for that bias.
# Run time: about three minutes on a laptop CPU.

# %% [markdown]
# ## Why this demo
#
# Demo 02 (BEACON MRL) asked what models read from short 5'UTRs.
# Here the same kind of 5'UTR sits at the start of a reporter mRNA of 830-905 nucleotides.
# Only the 5'UTR varies.
# The eGFP coding sequence and the 3' end are the same in every sequence.
# A pooled embedding is the mean over all positions, so the part that carries the signal is a small fraction of each vector.
# Models also differ in how much sequence they read at once: some read the whole mRNA, and some must cut or split it.
# If we compare models without checking this, we compare what they saw as much as what they learned.
#
# Terms (demo 01 defines embedding, layer, probe, untrained twin, k-mer control, covariate-only model and R²; demo 02 defines MRL and uAUG):
#
# - **Context length**: the maximum number of nucleotides that a model reads at once.
# - **Truncation**: the model reads only the first part of a long sequence.
# - **Chunking**: the model reads overlapping windows of a long sequence, and we average the windows.
# - **Variable fraction**: the fraction of the positions in a sequence that differ between sequences.
#
# Questions:
#
# 1. Which part of the sequence varies, and which simple properties predict MRL?
# 2. Does mean pooling over the long constant part hide the 5'UTR signal?
# 3. Which models beat a covariate-only model and a k-mer count of the 5'UTR alone?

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
# `MODELS` are the full-length models of the probe comparison; each one comes with its untrained twin.

# %%
MODEL = "rnafm"  # model of the maps
MODELS = ["rnafm", "utrlm", "orthrus_4track"]  # full-length models, each with its untrained twin
LAYER = "last"  # layer of the maps
COLLECTION, DATASET = "mRNABench", "mrl-sample-varying"
N_MAP = 3000
SEED = 0
COVARIATES = ["utr_length", "utr_gc", "uaug", "uaug_outframe", "uorf"]

# %% [markdown]
# ### Initialization
#
# structRFM reads at most 512 nucleotides, so its main embeddings skip this dataset.
# Two variants of structRFM handle longer inputs: truncation to the first 512 nt (`__trunc-w512`) and chunking into 512-nt windows (`__chunk-...`).
# The next cell adds every structRFM variant whose embeddings exist for all three splits.
# If it finds none, the notebook runs without structRFM.
# The variants are in the optional package `wp3-pooled-mRNABench-mrl-sample-varying-structrfm.tar.gz` (5.6 GB).

# %%
P.setup_style()
print(config.summary())
t_start = time.time()
ENTRIES = [("k-mer", "kmer", "k1-4")]
for m in MODELS:
    ENTRIES += [(m, m, data.trained(m)), (f"{m} untrained", m, data.RANDOM)]
LONG_VARIANTS = [
    t
    for t in (data.checkpoints("structrfm", variants=True) if "structrfm" in data.models() else [])
    if "__" in t
    and all(data.exists("precomputed", "structrfm", t, COLLECTION, DATASET, s) for s in P.SPLITS)
]
for t in LONG_VARIANTS:
    untrained = " untrained" if t.startswith(data.RANDOM) else ""
    ENTRIES.append((f"structrfm{untrained} {t.split('__')[1]}", "structrfm", t))
COLOURS = P.make_categorical_palette([e[0] for e in ENTRIES] + ["k-mer 5'UTR only"], "tab20")
logger.info("structRFM long-input variants found: %s", LONG_VARIANTS or "none")
logger.info("entries: %s", [e[0] for e in ENTRIES])

# %% [markdown]
# ## Data
#
# ### What the data measures
#
# The sequences are reporter mRNAs from Sample et al. (2019), collected by mRNABench.
# Each mRNA has a 5'UTR, the eGFP coding sequence and a 3' end.
# The label is the measured MRL (not scaled).
# We first find the parts that are the same in every sequence: the longest common start and the longest common end.

# %%
seqs = {
    s: data.sequences(COLLECTION, DATASET, s)["sequence"].str.upper().str.replace("U", "T")
    for s in P.SPLITS
}
allseq = pd.concat(seqs.values(), ignore_index=True)


def common_end(strings: pd.Series, reverse: bool = False, n_guess: int = 2000) -> int:
    """Length of the longest start (or end) that all strings share."""
    guess = strings.iloc[:n_guess].map(lambda x: x[::-1] if reverse else x)
    first, k = guess.iloc[0], 0
    while k < guess.str.len().min() and (guess.str[k] == first[k]).all():
        k += 1
    part = first[:k][::-1] if reverse else first[:k]
    assert (strings.str.endswith(part) if reverse else strings.str.startswith(part)).all()
    return k


PREFIX = common_end(allseq)
SUFFIX = common_end(allseq, reverse=True)
var_len = allseq.str.len() - PREFIX - SUFFIX
print(f"common start: {PREFIX} nt ({allseq.iloc[0][:PREFIX]})")
print(
    f"common end: {SUFFIX} nt, starts with {allseq.iloc[0][-SUFFIX:][:12]}... (the eGFP start codon ATG)"
)
print(
    f"variable part: {var_len.min()}-{var_len.max()} nt; sequence length {allseq.str.len().min()}-{allseq.str.len().max()} nt"
)


def utr_covariates(cov: pd.DataFrame | None, seq: pd.Series) -> pd.DataFrame:
    """5'UTR features: the 5'UTR is everything before the common end (start codon of eGFP)."""
    s = seq.str.upper().str.replace("U", "T")
    f = P.utr_features(s, (s.str.len() - SUFFIX).tolist())
    f["variable_fraction"] = (s.str.len() - PREFIX - SUFFIX).to_numpy() / s.str.len().to_numpy()
    return f


covs = {
    s: pd.concat([data.covariates(COLLECTION, DATASET, s), utr_covariates(None, seqs[s])], axis=1)
    for s in P.SPLITS
}
pd.DataFrame(
    [
        {
            "split": s,
            "sequences": f"{len(c):,}",
            "MRL mean": round(c.label.mean(), 2),
            "MRL sd": round(c.label.std(), 2),
            "5'UTR length (nt)": f"{c.utr_length.min()}-{c.utr_length.max()}",
            "with uAUG (%)": round(100 * c.uaug_any.mean(), 1),
        }
        for s, c in covs.items()
    ]
)

# %% [markdown]
# **What to look for.** A long common end (the eGFP coding sequence and the 3' end) and a short common start.
# Length and GC content of the full sequence then depend on the 5'UTR alone.
# We therefore compute every covariate on the 5'UTR.

# %% [markdown]
# ### Quality checks (QC)
#
# WP1 publishes simple QC checks for each dataset (demo 02 explains them).
# The next cell shows the checks of the train split, read from the local copy of the WP1 table (key `wp1_qc` of `config.toml`).
# Then we plot MRL against each 5'UTR covariate and fit covariate-only models.
# The test R² of the covariate-only model with all five covariates is the bar that every embedding must beat.

# %%
wp1 = qc.class_qc(COLLECTION, DATASET, "train")
display(wp1[["flag", "au_roc"]].round(3))  # noqa: F821

# %%
c = pd.concat(covs.values(), ignore_index=True)
fig, axes = plt.subplots(1, 5, figsize=(17, 3.2))
for ax, col in zip(axes, COVARIATES):
    rho = P.spearman(c[col], c.label)
    if c[col].nunique() <= 8:
        groups = sorted(c[col].unique())
        ax.boxplot([c.label[c[col] == g] for g in groups], showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1), [str(int(g)) for g in groups])
        ax.set_title(f"MRL by {col}\nSpearman rho = {rho:+.2f}")
    else:
        ax.hexbin(c[col], c.label, gridsize=35, mincnt=1, cmap="viridis")
        ax.set_title(f"MRL vs {col}\nSpearman rho = {rho:+.2f}")
    ax.set_xlabel(col)
    ax.set_ylabel("MRL")
fig.tight_layout()

# %%
base = pd.DataFrame(
    [
        P.covariate_baseline(covs, cols, "continuous")
        for cols in [["utr_length"], ["uaug"], COVARIATES]
    ]
)
base[["name", "val", "test", "ci_low", "ci_high"]].round(3)

# %% [markdown]
# ### Context length and pooling: what each model saw
#
# Two models can score differently because they saw different parts of the sequence, not because they learned different things.
# The table lists what each model does with an 830-905 nt input.
# The histogram shows the variable fraction: the share of each pooled vector that comes from the variable 5'UTR.

# %%
limits = pd.DataFrame(
    [
        {"model": "k-mer", "input": "full sequence", "note": "word counts; no limit"},
        {
            "model": "rnafm",
            "input": "full sequence",
            "note": "limit 1,024 nt; pretrained on non-coding RNA",
        },
        {
            "model": "utrlm",
            "input": "full sequence",
            "note": "no hard limit; pretrained on 5'UTRs (short)",
        },
        {
            "model": "orthrus_4track",
            "input": "full sequence",
            "note": "pretrained on full mature mRNAs",
        },
        {
            "model": "structrfm",
            "input": "variants only",
            "note": "limit 512 nt: " + (", ".join(LONG_VARIANTS) or "no variant yet"),
        },
    ]
)
display(limits)  # noqa: F821
fig, ax = plt.subplots(figsize=(5, 3))
ax.hist(100 * c.variable_fraction, bins=40, color="#7f7f7f")
ax.set_xlabel("variable fraction of the sequence (%)")
ax.set_ylabel("sequences")
ax.set_title(
    f"Variable 5'UTR part: {100 * c.variable_fraction.min():.1f}-{100 * c.variable_fraction.max():.1f}% "
    f"of the positions (n = {len(c):,})"
)
fig.tight_layout()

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
# ### 1. PCA maps: MRL or 5'UTR composition?
#
# **Why.** The largest directions of a pooled vector can follow composition more than the label.
# Here the composition of each vector mixes the variable 5'UTR with a long constant part.
#
# **How.** We take a random subset of the test split (`N_MAP` sequences, fixed seed) and draw PCA maps for `MODEL` and the k-mer control.
# We colour each map by MRL and by the 5'UTR covariates.
# The titles give the Spearman correlation (rho) of each colour with each axis.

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
    "5'UTR length": ct.utr_length.to_numpy(),
    "5'UTR GC": ct.utr_gc.to_numpy(),
    "uAUG count": ct.uaug.to_numpy(),
}
fig = P.map_grid(maps, colours, panel_size=2.6)
fig.suptitle(
    f"mrl-sample-varying test split, {len(keep):,} random sequences: PCA coloured by label and covariates",
    y=1.02,
)

# %% [markdown]
# **What to look for.** Compare the rho of MRL with the rho of 5'UTR length and GC in each row.
# The variable part is a small fraction of the positions (histogram above), and its composition still shapes the axes.

# %% [markdown]
# ### 2. Probes per layer: models against the covariate-only model and a 5'UTR-only k-mer count
#
# **Why.** A map shows two directions, and a probe tests all of them.
# A probe score needs two bars to mean something here: the covariate-only model, and a k-mer count that sees only the 5'UTR.
# The second bar tells us how much pooling over the constant part costs.
#
# **How.** For each model and layer, a ridge probe predicts MRL.
# The validation split chooses the ridge strength and the layer, and we report the test R² of the chosen layer.
# The k-mer control of the data folder counts words over the full sequence.
# We add a k-mer count over the 5'UTR alone, computed here from the sequences.
# If the 5'UTR-only count beats the full-sequence count, pooling over the constant part costs signal.

# %%
targets = {
    "MRL": ("continuous", "label"),
    "5'UTR length": ("continuous", "utr_length"),
    "uAUG count": ("continuous", "uaug"),
}
per, chosen, kept = P.layer_scan(
    ENTRIES,
    COLLECTION,
    DATASET,
    targets,
    extra=utr_covariates,
    keep={e[0]: "chosen" for e in ENTRIES},
)
K = {s: P.kmer_counts(seqs[s].str[:-SUFFIX].tolist()) for s in P.SPLITS}
y = {s: covs[s].label.to_numpy(float) for s in P.SPLITS}
r = P.probe_at("continuous", K, y)
kmer_utr = {
    "name": "k-mer 5'UTR only",
    "target": "MRL",
    "metric": "r2",
    "layer": "",
    "val": r["val"],
    "test": r["test"],
    "ci_low": r["ci_low"],
    "ci_high": r["ci_high"],
}
kept["k-mer 5'UTR only"] = {**K, "layer": ""}
logger.info("probes done after %.0f s", time.time() - t_start)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
P.plot_layer_curves(per, "MRL", axes[0], COLOURS)
axes[0].axhline(base.iloc[-1].val, color="grey", ls="--", lw=1, label="covariates only")
axes[0].axhline(
    kmer_utr["val"], color=COLOURS["k-mer 5'UTR only"], ls=":", lw=1.5, label="k-mer 5'UTR only"
)
axes[0].set_title("MRL probe per layer (validation R²)\nopen circle = chosen layer")
axes[0].legend(fontsize=7, ncol=2)
t = pd.concat(
    [
        base.iloc[[-1]].assign(name="covariates only"),
        pd.DataFrame([kmer_utr]),
        chosen[chosen.target == "MRL"],
    ],
    ignore_index=True,
)
t["label"] = [n if not isinstance(l, str) or not l else f"{n} ({l})" for n, l in zip(t.name, t.layer)]
P.bar_compare(axes[1], t, label="label")
for patch, n in zip(axes[1].patches, t.name):
    patch.set_color("grey" if n.startswith("covariates") else COLOURS.get(n, "tab:blue"))
axes[1].axvline(base.iloc[-1].test, color="grey", ls="--", lw=1)
axes[1].set_xlabel("test R² at the layer chosen on validation")
axes[1].set_title(f"MRL: covariates only = {base.iloc[-1].test:.3f} (grey dashed line)")
fig.tight_layout()

# %%
wide = chosen.pivot(index="name", columns="target", values="test").loc[
    [e[0] for e in ENTRIES], list(targets)
]
wide.loc["k-mer 5'UTR only", "MRL"] = kmer_utr["test"]
wide.round(3)

# %% [markdown]
# **What to look for.**
#
# - Compare "k-mer" (full sequence) with "k-mer 5'UTR only": the difference is the cost of the constant part.
# - Compare each trained model with its untrained twin.
# - Compare the structRFM variants, if the notebook found any: truncation keeps the whole 5'UTR, and chunking averages windows that are mostly constant.
# - The table shows that every vector holds 5'UTR length, the twins included.
#
# **Pitfalls.** Trained Orthrus holds values of about 1e10 to 1e11 in `body_1` to `body_5`, and `body_2` to `body_5` are identical to float32 precision.
# `stem`, `body_6` and the untrained twin are normal, and the cause is not known (see demo 02).
# Do not draw conclusions about Orthrus from `body_1` to `body_5`.

# %% [markdown]
# ### 3. Stratify: does the score depend on the variable fraction?
#
# **Why.** If pooling dilutes the 5'UTR signal, short 5'UTRs (the smallest variable fraction) should score lowest.
# One mean score over all test sequences cannot show this.
#
# **How.** We split the test sequences into three equal groups by 5'UTR length (short, middle, long).
# In each group we compute the test R² of the probes from section 2 and of the covariate-only model.
# All probes are trained once on the whole train split; only the scoring is split.

# %%
q = pd.qcut(covs["test"].utr_length, 3, labels=["short", "middle", "long"])
rows = []
for name, Xk in kept.items():
    Xs = {s: Xk[s] for s in P.SPLITS}
    pred = P.probe_at("continuous", Xs, y, ci=False)["pred_test"]
    for g in ["short", "middle", "long"]:
        m = (q == g).to_numpy()
        rows.append(
            {"name": name, "5'UTR group": g, "test R²": P.score("continuous", y["test"][m], pred[m])}
        )
C = {s: P.covariate_matrix(covs[s], COVARIATES) for s in P.SPLITS}
pred = P.probe_at("continuous", C, y, ci=False)["pred_test"]
for g in ["short", "middle", "long"]:
    m = (q == g).to_numpy()
    rows.append(
        {
            "name": "covariates only",
            "5'UTR group": g,
            "test R²": P.score("continuous", y["test"][m], pred[m]),
        }
    )
strat = pd.DataFrame(rows).pivot(index="name", columns="5'UTR group", values="test R²")[
    ["short", "middle", "long"]
]
ranges = covs["test"].groupby(q, observed=True).utr_length.agg(["min", "max"])
fig, ax = plt.subplots(figsize=(7, 4))
strat.T.plot(ax=ax, marker="o", color=[COLOURS.get(n, "grey") for n in strat.index])
ax.set_xticks(
    range(3),
    [f"{g}\n{ranges.loc[g, 'min']}-{ranges.loc[g, 'max']} nt" for g in ["short", "middle", "long"]],
)
ax.set_ylabel("test R² within the group")
ax.set_title(f"MRL probe score by 5'UTR length group (n = {len(q) // 3:,} test sequences per group)")
ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()
strat.round(3)

# %% [markdown]
# **What to look for.** Compare the shape of each line with the covariate-only line.
# A pooling effect would show as model lines that rise while the covariate-only line stays flat.
# Here every line is lower for long 5'UTRs than for short ones, the covariate-only line included.
# (The two Orthrus lines peak in the middle group.)
# The fall therefore comes from the data (MRL is harder to predict for long 5'UTRs), and not from pooling.
# The k-mer count of the 5'UTR alone stays a little above the full-sequence count in every group.
# The constant part adds the same counts to every sequence, and a linear probe can ignore a shared part.
#
# **Pitfalls.** A split by a property also changes the label range in each group.
# Always draw a covariate-only line in the same plot, so that you can see that change.

# %% [markdown]
# ## From QC to interpretation
#
# The seven steps of demo 01 (planted_gc), applied to this dataset:
#
# 1. **Describe.** We found the constant start and end of the sequences and computed every covariate on the variable 5'UTR only (data section).
#    The WP1 table gives the checks of the train split.
# 2. **Baseline.** The covariate-only model with five 5'UTR covariates sets the bar for every embedding.
# 3. **Controls.** Each model comes with its untrained twin.
#    The k-mer control counts the full sequence, and a second k-mer count sees the 5'UTR only (section 2).
# 4. **Select on validation, test once.** The validation split chooses the ridge strength and the layer of every probe (section 2).
# 5. **Interpret.** PCA maps (section 1) and probes per layer (section 2).
#    Before that, check what each model saw: the whole sequence, a truncated part or chunks.
# 6. **Remove or stratify the confounder.** We stratified the scores by 5'UTR length, which sets the variable fraction (section 3).
#    With per-nucleotide embeddings we could pool over the 5'UTR only; they are not precomputed for this dataset.
# 7. **Report per group.** Report the score per 5'UTR length group, next to the covariate-only line.

# %% [markdown]
# ## Takeaways
#
# With the default parameters:
#
# - Only 3-11% of the positions vary.
#   For a linear probe on counts, the constant part costs little: the 5'UTR-only k-mer count beats the full-sequence count by about 0.02 R².
# - No embedding beats the five 5'UTR covariates (test R² 0.435).
#   Trained models reach 0.19-0.28 and untrained twins at most 0.05, except the untrained Orthrus (0.29).
# - Truncated and chunked structRFM give the same score, because both keep the whole 5'UTR.
# - Scores are lower for long 5'UTRs than for short ones, for every model and for the covariates alike.

# %% [markdown]
# ## Try it yourself
#
# 1. Other model: add `"structrfm"` variants or `"ribonanzanet"` (skipped here: 512-nt limit) and explain what is missing.
# 2. Other layer: set `LAYER = "stem"`, where each vector is close to a pure composition count.
# 3. Other dataset: compare with demo 02 (BEACON MRL), where the sequence is the 5'UTR alone.

# %%
logger.info("notebook run time: %.0f s", time.time() - t_start)
