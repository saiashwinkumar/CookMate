"""Pairwise recipe similarity statistics and the notebook histogram."""

from collections.abc import Mapping
from io import BytesIO

import numpy as np
import pandas as pd


def similarity_distribution(
    recipe_vectors: Mapping, recipe_names: Mapping
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Return the cosine matrix, unique off-diagonal scores and percentiles."""
    from sklearn.metrics.pairwise import cosine_similarity

    names = [recipe_names[i] for i in recipe_vectors]
    matrix = cosine_similarity(np.vstack(list(recipe_vectors.values())))
    scores = matrix[np.triu_indices(len(matrix), k=1)]
    summary = pd.Series(scores).describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return pd.DataFrame(matrix, index=names, columns=names), scores, summary


def similarity_histogram(pairwise_scores: np.ndarray) -> bytes:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.hist(pairwise_scores, bins=25, color="#247B91", edgecolor="white")
    median = np.median(pairwise_scores)
    ax.axvline(
        median,
        color="#BC4929",
        linestyle="--",
        linewidth=2,
        label=f"Median similarity = {median:.3f}",
    )
    ax.set(xlabel="Cosine similarity", ylabel="Number of recipe pairs")
    ax.set_title(
        f"Recipe similarity distribution ({len(pairwise_scores)} pairs)", loc="left", weight="bold"
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    with BytesIO() as png:
        fig.savefig(png, format="png", dpi=120)
        plt.close(fig)
        return png.getvalue()
