"""Rough-draft figures for the Visuals Mini-Deliverable (SIADS 699).

Three of the five figures use real, already-committed results (category
distribution computed from the real DeepFashion annotations, the naive-
vs-trained baseline comparison from Checklist-documented numbers, and the
margin x num_steps heatmap from reports/staged_search_stage_3.csv +
margin_iteration2.csv). The last two (compatibility engine) are explicitly
mockups: that component hasn't been built yet, so they're drawn with
illustrative, clearly-labeled placeholder data, not measured results.
Figure 4 sketches a generic compatibility-score comparison; figure 5
sketches FITB accuracy and ROC-AUC specifically, the standard
compatibility-task metrics (Vasileva et al.) this project already
committed to using, and includes Vasileva et al.'s real published
numbers (verified via the paper/its repo, not quoted from memory) as
a reference point alongside the fabricated "ours" placeholder. The
whole figure is still marked illustrative, since the engine itself
isn't built and this isn't a finished result yet, even though that
one reference number is real.

Run directly:
    python scripts/generate_visuals_plan_figures.py
Outputs 5 PNGs to reports/figures/ (gitignored, regenerate as needed),
plus a combined reports/figures/visuals_mini_deliverable.pdf (one
figure per page) for sharing as a single file.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from stylematch.config import FIGURES_DIR, REPORTS_DIR
from stylematch.similarity.dataset import DeepFashionCAPDataset

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,  # sharper after Google Docs/Word's inevitable shrink-to-page-width
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
    }
)

ACCENT = "#2a6f97"  # the one meaningful accent color, reused consistently across figures
NEUTRAL = "#9aa5ad"
CITED = "#8a6d3b"  # distinct from NEUTRAL/ACCENT: a real citation's value, not fabricated or our own
EYEBROW_COLOR = "#8a8a8a"
HEADLINE_COLOR = "#222222"


def add_header(fig, eyebrow: str, headline: str, eyebrow_y: float, headline_y: float, headline_fontsize: float = 11) -> None:
    """Small grey label naming the figure, then a bold headline stating
    its one takeaway, both left-aligned at the top of the figure."""
    fig.text(0.02, eyebrow_y, eyebrow.upper(), fontsize=8.5, color=EYEBROW_COLOR, ha="left", fontweight="bold")
    fig.text(0.02, headline_y, headline, fontsize=headline_fontsize, color=HEADLINE_COLOR, ha="left", fontweight="bold")


def figure_1_category_distribution() -> None:
    """Real data: per-category image counts in the train split. Left
    panel: all 46, color-coded kept (blue) vs. excluded (gray) --
    small excluded categories are unreadable slivers here, since Dress
    alone is a ~4700x range away. Right panel: just the 25 excluded
    categories, re-zoomed to their own range so they're readable too.
    2 panels, not 3 (dropped the earlier separate "kept" zoom), to
    keep total width print-friendly for the final Word/PDF doc."""
    ds = DeepFashionCAPDataset(split="train", min_images_per_category=4, num_categories=None, max_images_per_category=None)
    counts = pd.Series([s[1] for s in ds.samples]).value_counts()

    with open(REPORTS_DIR.parent / "data" / "raw" / "deepfashion" / "list_category_cloth.txt") as f:
        lines = f.readlines()[2:]
    cat_names = {i: line.split()[0] for i, line in enumerate(lines)}

    counts = counts.rename(index=cat_names).sort_values(ascending=True)

    zoom_cutoff = 1000  # the real, final category_inclusion_threshold
    excluded = counts[counts < zoom_cutoff]
    num_kept = (counts >= zoom_cutoff).sum()
    num_excluded = len(excluded)
    colors = [ACCENT if v >= zoom_cutoff else NEUTRAL for v in counts.values]

    fig, (ax_full, ax_excluded) = plt.subplots(
        1, 2, figsize=(10, 9.5), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    ax_full.barh(counts.index, counts.values, color=colors, height=0.7)
    ax_full.set_xlabel("Images in train split (linear)")
    ax_full.set_ylabel("DeepFashion garment category")
    ax_full.set_title("All 46 categories", fontsize=10, loc="left")
    ax_full.tick_params(axis="y", labelsize=7)
    ax_full.spines["left"].set_visible(False)
    ax_full.annotate(
        f"{counts.idxmax()}: {counts.max():,}",
        xy=(counts.max(), len(counts) - 1),
        xytext=(-6, 0), textcoords="offset points", va="center", ha="right",
        fontsize=8, color="white", fontweight="bold",
    )
    ax_full.axhline(num_excluded - 0.5, color="#555555", linewidth=1, linestyle=":")
    ax_full.legend(
        handles=[
            Patch(color=ACCENT, label=f"Kept for training ({num_kept}, >= {zoom_cutoff:,} images)"),
            Patch(color=NEUTRAL, label=f"Excluded ({num_excluded}, right panel)"),
        ],
        loc="lower right", fontsize=7.5, frameon=False,
    )

    ax_excluded.barh(excluded.index, excluded.values, color=NEUTRAL, height=0.7)
    ax_excluded.set_xlabel("Images in train split (linear, zoomed)")
    ax_excluded.set_title(f"Zoomed: the {num_excluded} excluded categories", fontsize=10, loc="left")
    ax_excluded.tick_params(axis="y", labelsize=7)
    ax_excluded.spines["left"].set_visible(False)
    ax_excluded.annotate(
        f"{excluded.idxmin()}: {excluded.min()}",
        xy=(excluded.min(), 0),
        xytext=(6, 0), textcoords="offset points", va="center",
        fontsize=8, color=NEUTRAL,
    )

    add_header(
        fig,
        eyebrow="Figure 1 — DeepFashion category sizes",
        headline=f"Category sizes span a {counts.max() // counts.min()}x range — restricted training to\n"
        f"the {num_kept} categories with enough images for stable batches",
        eyebrow_y=0.975, headline_y=0.925, headline_fontsize=10.5,
    )
    fig.text(
        0.02, 0.01,
        "Figure 1. Real image counts per DeepFashion category (train split, 46 categories qualifying\n"
        f"with >=4 images). Range: {counts.min()}-{counts.max():,} images, a {counts.max() // counts.min()}x "
        f"imbalance. Blue = the {num_kept} categories kept\n"
        f"for training/evaluation (>= {zoom_cutoff:,} images); gray = the {num_excluded} excluded, "
        "re-zoomed in the right panel.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 0.89))
    fig.savefig(FIGURES_DIR / "01_category_distribution.png", bbox_inches="tight")
    plt.close(fig)


# Added later for the final report (not part of the original Visuals
# Mini-Deliverable's 5 figures) -- Figure 2, the real same-category
# attribute-overlap distribution. Exhaustive pairwise computation is
# intractable for the biggest categories (Dress alone has ~1.36
# billion pairs), so categories above EXACT_PAIR_CAP are estimated
# from a random subsample of their own items. Each category's
# proportions are weighted EQUALLY (not by its real population pair
# count) when averaging across the 21 categories, matching how the
# real CategoryBalancedBatchSampler treats them during training: equal
# images_per_category per batch, regardless of a category's real size.
EXACT_PAIR_CAP = 3000
ATTRIBUTE_OVERLAP_SEED = 0


def _shared_attribute_tally(attr_matrix: np.ndarray) -> np.ndarray:
    """attr_matrix: (n, 1000) bool, active = value==1 in the raw
    DeepFashion CAP encoding. Returns [count_0, count_1, count_2,
    count_3plus] over every distinct pair in attr_matrix."""
    n = attr_matrix.shape[0]
    shared = attr_matrix.astype(np.int32) @ attr_matrix.T.astype(np.int32)
    pair_counts = shared[np.triu_indices(n, k=1)]
    return np.array(
        [(pair_counts == 0).sum(), (pair_counts == 1).sum(), (pair_counts == 2).sum(), (pair_counts >= 3).sum()],
        dtype=np.int64,
    )


def figure_2_attribute_overlap() -> None:
    """Real data: same-category attribute-overlap distribution, the
    sparsity that motivates the graded miner's tier definitions."""
    ds = DeepFashionCAPDataset(split="train", min_images_per_category=1000, num_categories=None, max_images_per_category=None)
    by_category: dict[int, list] = {}
    for _, cat, attr in ds.samples:
        by_category.setdefault(cat, []).append(attr)

    rng = np.random.default_rng(ATTRIBUTE_OVERLAP_SEED)
    per_category_percentages = []
    for attrs in by_category.values():
        attr_matrix = np.array(attrs) == 1
        if attr_matrix.shape[0] > EXACT_PAIR_CAP:
            idx = rng.choice(attr_matrix.shape[0], size=EXACT_PAIR_CAP, replace=False)
            attr_matrix = attr_matrix[idx]
        tally = _shared_attribute_tally(attr_matrix)
        per_category_percentages.append(tally / tally.sum() * 100)

    percentages = np.mean(per_category_percentages, axis=0)
    labels = ["0 shared", "1 shared", "2 shared", "3+ shared"]
    colors = [NEUTRAL, NEUTRAL, ACCENT, ACCENT]  # tier A (2+) is the miner's "high overlap" tier

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(labels, percentages, color=colors, width=0.6)
    ax.set_ylabel("Share of same-category pairs (%)")
    for bar, val in zip(bars, percentages):
        ax.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                     textcoords="offset points", ha="center", fontsize=10, fontweight="bold")

    add_header(
        fig,
        eyebrow="Figure 2 — DeepFashion attribute overlap",
        headline="Same-category attribute overlap is sparse — most pairs\nshare 0 or 1 attribute, not 2+",
        eyebrow_y=0.97, headline_y=0.885, headline_fontsize=10.5,
    )
    fig.text(
        0.02, 0.01,
        "Figure 2. Real same-category attribute-overlap distribution, averaged equally across the 21\n"
        "qualifying categories (train split). Large categories subsampled to 3,000 items for tractability\n"
        "(exhaustive pairwise computation is infeasible at Dress's full 52,138). Gray = tiers B/C (0-1 shared,\n"
        "the bulk of real pairs); blue = tier A (2+ shared, the miner's \"high overlap\" definition).",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.22, 1, 0.82))
    fig.savefig(FIGURES_DIR / "02_attribute_overlap.png", bbox_inches="tight")
    plt.close(fig)


def figure_3_similarity_benchmark() -> None:
    """Real data: zero-shot Marqo-FashionCLIP baseline vs. our
    fine-tuned similarity model, both real official test-set metrics
    (same protocol, same test split). Both metrics are percentages on
    the same 0-100 scale, so one panel works here, unlike the
    compatibility benchmark below (FITB % vs. AUC need two)."""
    metrics = ["Retrieval\naccuracy", "Attribute-aware\naccuracy"]
    zero_shot = [64.6, 38.3]
    ours = [66.4, 22.1]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bars1 = ax.bar(x - width / 2, zero_shot, width, color=NEUTRAL, label="Marqo-FashionCLIP, zero-shot")
    bars2 = ax.bar(x + width / 2, ours, width, color=ACCENT, label="Our fine-tuned model")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}%", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    add_header(
        fig,
        eyebrow="Figure — similarity benchmark",
        headline="Fine-tuning barely helped retrieval accuracy, and\nhurt attribute-aware accuracy",
        eyebrow_y=0.97, headline_y=0.88, headline_fontsize=10.5,
    )
    fig.text(
        0.02, 0.01,
        "Figure. Real official test-set results, similarity engine. Zero-shot = the same Marqo-FashionCLIP\n"
        "backbone, untrained, no projection head. Fine-tuning added a small gain on retrieval accuracy but\n"
        "regressed on attribute-aware accuracy, a genuinely mixed result, not a clean win.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.84))
    fig.savefig(FIGURES_DIR / "similarity_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def figure_6_compatibility_benchmark() -> None:
    """Real data: zero-shot baseline, Vasileva et al.'s paper and
    released-checkpoint numbers (both verified against their repo, not
    quoted from memory), and our fine-tuned model -- all four on the
    same real official test-set protocol. Two panels (FITB %, AUC),
    since the two metrics don't share a scale."""
    labels = ["Zero-shot\n(Marqo-FashionCLIP)", "Vasileva et al.\n(paper)", "Vasileva et al.\n(released ckpt)", "Ours\n(fine-tuned)"]
    fitb = [55.1, 55.3, 57.6, 68.6]
    auc = [0.789, 0.86, 0.88, 0.938]
    colors = [NEUTRAL, CITED, CITED, ACCENT]

    fig, (ax_fitb, ax_auc) = plt.subplots(2, 1, figsize=(6.5, 7.5))

    bars = ax_fitb.bar(labels, fitb, color=colors, width=0.6)
    ax_fitb.set_ylabel("FITB accuracy (%)")
    ax_fitb.set_ylim(0, 85)
    ax_fitb.tick_params(axis="x", labelsize=8)
    for bar, val in zip(bars, fitb):
        ax_fitb.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    bars = ax_auc.bar(labels, auc, color=colors, width=0.6)
    ax_auc.set_ylabel("Compatibility AUC")
    ax_auc.set_ylim(0, 1.05)
    ax_auc.tick_params(axis="x", labelsize=8)
    for bar, val in zip(bars, auc):
        ax_auc.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3),
                         textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    add_header(
        fig,
        eyebrow="Figure — compatibility benchmark",
        headline="Our fine-tuned model beats the zero-shot baseline and\nboth of Vasileva et al.'s real published numbers",
        eyebrow_y=0.98, headline_y=0.93, headline_fontsize=10.5,
    )
    fig.text(
        0.02, 0.012,
        "Figure. Real official test-set results, compatibility engine. Gray = untrained baseline; gold =\n"
        "Vasileva et al.'s real published numbers (paper and released checkpoint, verified against their repo);\n"
        "blue = ours. See Discussion for the honest backbone-strength caveat on the Vasileva comparison.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.88))
    fig.savefig(FIGURES_DIR / "compatibility_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def figure_2_baseline_comparison() -> None:
    """Real data, but illustrative: random vs. naive color-histogram
    vs. trained model, same metric, same tiny 20-category validation
    subset, using hyperparameters the later full-scale sweep
    superseded. Marked illustrative rather than carrying a long caveat
    explanation — this will be redone on the full-scale final config
    (margin=0.7, num_steps=100) before the final report."""
    methods = ["Random\nchance", "Naive color\nhistogram", "Trained similarity\nmodel (ours)"]
    accuracy = [3.8, 18.75, 53.75]
    colors = [NEUTRAL, NEUTRAL, ACCENT]

    fig, ax = plt.subplots(figsize=(6, 5.6))
    bars = ax.bar(methods, accuracy, color=colors, width=0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Top-1 retrieval accuracy (%)")
    add_header(
        fig,
        eyebrow="Figure 2 — similarity model vs. naive baseline",
        headline="Learned embeddings beat a hand-crafted color baseline\nby >2.8x, not just random chance",
        eyebrow_y=0.97, headline_y=0.905,
    )
    fig.text(
        0.02, 0.845,
        "ILLUSTRATIVE — based on a small 20-category subset, not the full-scale final config.",
        fontsize=8.5, color="#a05a2c", ha="left", style="italic", fontweight="bold",
    )
    for ax_bar in (ax,):
        ax_bar.text(
            0.5, 0.5, "ILLUSTRATIVE",
            fontsize=22, color="#cccccc", ha="center", va="center", rotation=30,
            alpha=0.6, fontweight="bold", transform=ax_bar.transAxes,
        )
    for bar, val in zip(bars, accuracy):
        ax.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 4),
                     textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
    fig.text(
        0.02, 0.01,
        "Figure 2. Same stratified 20-category validation subset, same metric (top-1 nearest-neighbor by "
        "category). Will be redone on the full-scale final config (margin=0.7, num_steps=100) before the final report.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.78))
    fig.savefig(FIGURES_DIR / "02_baseline_comparison.png", bbox_inches="tight")
    plt.close(fig)


def figure_3_margin_numsteps_heatmap() -> None:
    """Real data: margin x num_steps improvement, from the original
    sweep's stage 3 (margin=0.5 row) + margin iteration #2
    (margin=0.7, 1.0 rows)."""
    stage3 = pd.read_csv(REPORTS_DIR / "staged_search_stage_3.csv")
    iter2 = pd.read_csv(REPORTS_DIR / "margin_iteration2.csv")
    combined = pd.concat([stage3, iter2], ignore_index=True)

    pivot = combined.pivot(index="margin", columns="num_steps", values="improvement")
    pivot = pivot.sort_index(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    vmax = combined["improvement"].abs().max()
    im = ax.imshow(pivot.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("num_steps")
    ax.set_ylabel("margin")

    peak_val = pivot.values.max()
    cmap = plt.get_cmap("RdBu")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            is_peak = val == peak_val
            # Pick white or black text based on this cell's actual rendered
            # color, not a fixed guess — dark navy cells (strong positive
            # improvement, like the peak) need white text; pale cells need
            # black, so every cell stays legible regardless of position on
            # the colormap.
            normalized = 0.5 + 0.5 * (val / vmax) if vmax else 0.5
            r, g, b, _ = cmap(normalized)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            text_color = "white" if luminance < 0.6 else "black"
            ax.text(
                j, i, f"{val:+.3f}", ha="center", va="center",
                fontsize=9, fontweight="bold" if is_peak else "normal",
                color=text_color,
            )
            if is_peak:
                ax.add_patch(
                    plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=text_color, lw=2.5)
                )

    add_header(
        fig,
        eyebrow="Figure 3 — hyperparameter tuning: margin x num_steps",
        headline="Different margins peak at different num_steps —\nmargin=0.7 wants 100 steps, margin=0.5 wants 60",
        eyebrow_y=0.97, headline_y=0.895,
    )
    fig.colorbar(im, ax=ax, label="improvement (top-1 accuracy, after - before)", shrink=0.8)
    fig.text(
        0.02, 0.01,
        "Figure 3. Real results, Great Lakes jobs 66002496 + 66049320, drawn from all 46 real categories with "
        "no per-category image cap (not a capped subset) — each short run still only samples a small slice of "
        "that pool per step, not every image at once. Boxed cell = best config found: margin=0.7, num_steps=100, "
        "improvement=+0.167.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.8))
    fig.savefig(FIGURES_DIR / "03_margin_numsteps_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def figure_4_compatibility_engine_mockup() -> None:
    """ILLUSTRATIVE ONLY: the compatibility engine hasn't been built
    yet. This sketches the intended figure shape (analogous to figure
    2's story, for the compatibility engine instead), using fabricated
    numbers, so it's visually distinct from the real figures above."""
    rng = np.random.default_rng(0)
    true_pairs = rng.normal(0.72, 0.1, 500).clip(0, 1)
    random_pairs = rng.normal(0.38, 0.15, 500).clip(0, 1)

    fig, ax = plt.subplots(figsize=(6, 5.3))
    ax.hist(random_pairs, bins=25, alpha=0.5, color=NEUTRAL, label="Random outfit pairs", hatch="//")
    ax.hist(true_pairs, bins=25, alpha=0.5, color=ACCENT, label="Real outfit pairs", hatch="//")
    ax.set_xlabel("Compatibility score")
    ax.set_ylabel("Count")
    ax.legend(frameon=False, fontsize=9)
    add_header(
        fig,
        eyebrow="Figure 4 (planned) — compatibility score, true vs. random pairs",
        headline="PLANNED: real outfit pairs should score higher than random pairs",
        eyebrow_y=0.96, headline_y=0.88,
    )
    fig.text(
        0.02, 0.78,
        "What this compares, once built: the compatibility score for items actually\n"
        "worn together in a real outfit vs. items paired at random — to check the\n"
        "model tells coordinated outfits apart from mismatched ones. Illustrative,\n"
        "not real data.",
        fontsize=8.5, color="#444444", ha="left", va="top",
    )
    fig.text(
        0.5, 0.45, "ILLUSTRATIVE — MOCKUP\nNOT REAL DATA",
        fontsize=22, color="#cccccc", ha="center", va="center", rotation=30,
        alpha=0.6, fontweight="bold", transform=ax.transAxes,
    )
    fig.text(
        0.02, 0.01,
        "Figure 4 (planned). Compatibility engine not yet built. This sketches the\n"
        "intended figure once it exists: a compatibility-score histogram for true vs.\n"
        "random outfit pairs. Numbers shown are fabricated.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.65))
    fig.savefig(FIGURES_DIR / "04_compatibility_engine_mockup.png", bbox_inches="tight")
    plt.close(fig)


def figure_5_compatibility_engine_metrics_mockup() -> None:
    """ILLUSTRATIVE, mark the whole figure as such for now: the
    compatibility engine hasn't been built yet, so even though
    Vasileva et al.'s (2018, ECCV) published numbers (AUC=0.86,
    FITB=55.3%, Polyvore Outfits nondisjoint split — verified via
    https://arxiv.org/abs/1803.09196 and the paper's own repo
    https://github.com/mvasil/fashion-compatibility, not quoted from
    memory) are real, "ours" next to it is fabricated, and this whole
    figure is still just a plan for what we'll report once the engine
    exists — not treated as a finished result yet."""
    VASILEVA_FITB = 55.3
    VASILEVA_AUC = 0.86
    CITED = "#8a6d3b"  # distinct from NEUTRAL/ACCENT: this bar's value is a real citation, not fabricated

    # Stacked vertically (not side-by-side) and narrow enough (6.5in) to
    # fit a portrait page/doc without shrinking -- the original 11in-wide
    # side-by-side layout had to shrink by ~40% to fit a standard page,
    # which hit this figure's already-small text hardest.
    fig, (ax_fitb, ax_roc) = plt.subplots(2, 1, figsize=(6.5, 10.5))

    # Panel A: FITB accuracy — random guess, the real Vasileva et al.
    # published number (for scale/context), and our fabricated
    # placeholder.
    fitb_methods = ["Random\nguess (1-of-4)", "Vasileva et al. 2018", "Compatibility model\n(ours)"]
    fitb_acc = [25.0, VASILEVA_FITB, 65.0]
    colors = [NEUTRAL, CITED, ACCENT]
    ax_fitb.bar(fitb_methods, fitb_acc, color=colors, width=0.6)
    ax_fitb.set_ylim(0, 100)
    ax_fitb.set_ylabel("FITB accuracy (%)")
    ax_fitb.set_title("Fill-in-the-blank accuracy", fontsize=10, loc="left")
    for i, val in enumerate(fitb_acc):
        ax_fitb.annotate(f"{val:.1f}%", xy=(i, val), xytext=(0, 4),
                          textcoords="offset points", ha="center", fontsize=10, fontweight="bold")

    # Panel B: our illustrative ROC curve vs. the random diagonal.
    # Vasileva et al.'s AUC is cited as a reference number, not drawn
    # as a curve — their actual curve shape isn't something we have,
    # and fabricating one for a real citation would misrepresent it.
    fpr = np.linspace(0, 1, 200)
    tpr = np.power(fpr, 0.4)
    auc = np.trapezoid(tpr, fpr)
    ax_roc.plot(fpr, tpr, color=ACCENT, lw=2, label=f"Compatibility model (AUC={auc:.2f})")
    ax_roc.plot([0, 1], [0, 1], color=NEUTRAL, lw=1.5, linestyle="--", label="Random (AUC=0.50)")
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC curve (compatible vs. incompatible)", fontsize=10, loc="left")
    ax_roc.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax_roc.set_aspect("equal")
    ax_roc.text(
        0.04, 0.96,
        f"For reference: Vasileva et al. 2018\nreported AUC={VASILEVA_AUC} (published).\nCurve shape not published —\nnumber only, not plotted.",
        fontsize=7.5, color=CITED, va="top", ha="left", transform=ax_roc.transAxes,
    )

    for ax in (ax_fitb, ax_roc):
        ax.text(
            0.5, 0.5, "ILLUSTRATIVE\nMOCKUP",
            fontsize=18, color="#cccccc", ha="center", va="center", rotation=30,
            alpha=0.7, fontweight="bold", transform=ax.transAxes,
        )

    add_header(
        fig,
        eyebrow="Figure 5 (planned) — compatibility engine evaluation metrics",
        headline="PLANNED: fill-in-the-blank accuracy and ROC-AUC, the standard\n"
        "outfit-compatibility metrics (Vasileva et al.) — illustrative,\n"
        "not a finished result",
        eyebrow_y=0.985, headline_y=0.92,
    )
    fig.text(
        0.02, 0.025,
        "Figure 5 (planned). Compatibility engine not yet built. FITB = pick the\n"
        "correct missing item from 4 candidates (random guess = 25%); ROC-AUC =\n"
        "compatible-vs-incompatible pair classification. Vasileva et al. 2018\n"
        "(Polyvore Outfits, nondisjoint split) is a real published number, included\n"
        "for scale; \"ours\" is a fabricated placeholder. Marked illustrative\n"
        "throughout since the engine itself isn't built.",
        fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.84))
    fig.savefig(FIGURES_DIR / "05_compatibility_engine_metrics_mockup.png", bbox_inches="tight")
    plt.close(fig)


FIGURE_FILENAMES = [
    "01_category_distribution.png",
    "02_baseline_comparison.png",
    "03_margin_numsteps_heatmap.png",
    "04_compatibility_engine_mockup.png",
    "05_compatibility_engine_metrics_mockup.png",
]


def bundle_into_pdf() -> None:
    """Combines the 5 PNGs into one multi-page PDF (one figure per
    page, in order) so the whole set can be shared as a single file."""
    from PIL import Image

    pages = [Image.open(FIGURES_DIR / name).convert("RGB") for name in FIGURE_FILENAMES]
    pdf_path = FIGURES_DIR / "visuals_mini_deliverable.pdf"
    pages[0].save(pdf_path, save_all=True, append_images=pages[1:])
    print(f"Saved combined PDF to {pdf_path}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure_1_category_distribution()
    figure_2_baseline_comparison()
    figure_3_margin_numsteps_heatmap()
    figure_4_compatibility_engine_mockup()
    figure_5_compatibility_engine_metrics_mockup()
    print(f"Saved 5 figures to {FIGURES_DIR}")
    bundle_into_pdf()


if __name__ == "__main__":
    main()
