import matplotlib
matplotlib.use("Agg")  # non-interactive backend: avoids GUI-thread errors when
                        # called from Flask (which doesn't run on the main thread)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from type_defs import Paper
import logging
logger = logging.getLogger(__name__)

def plot_clusters(embeddings_2d: np.ndarray, papers : list[Paper]) -> None:
    """Save a 2D scatter plot visualizing the paper clusters.

    Colors each paper by its theme (paper["theme"]) and annotates it with
    a short version of its title, so clusters can be visually inspected
    for sanity — e.g. to check whether papers that seem topically related
    ended up in the same folder. Writes the plot to cluster_plot.png in
    the current working directory, overwriting any previous plot.

    Args:
        embeddings_2d: A 2D array of shape (n_papers, 2), typically
            produced by reduce_dimensions(embeddings, n_components=2).
            Must be in the same order as papers.
        papers: The papers being visualized, each with a "title" and
            "theme" key. Must be the same length and order as
            embeddings_2d.

    Returns:
        None. Writes cluster_plot.png as a side effect and logs the
        file path.
    """
    themes = [p["theme"] for p in papers]
    unique_themes = sorted(set(themes))
    n = len(unique_themes)

    cmap = plt.get_cmap("gist_rainbow",n)
    color_map = {theme : cmap(i) for i, theme in enumerate(unique_themes)}
    point_colors = [color_map[t] for t in themes]

    plt.figure(figsize=(14,10))
    plt.scatter(embeddings_2d[:,0], embeddings_2d[:,1], c=point_colors, s=50)

    for i, paper in enumerate(papers):
        x, y = embeddings_2d[i, 0], embeddings_2d[i, 1]
        plt.annotate(str(paper["title"])[:20], (x, y), fontsize=11, xytext=(3,3), textcoords="offset points")

    legend_handles = [mpatches.Patch(color=color_map[t], label=t) for t in unique_themes]
    plt.legend(handles=legend_handles, bbox_to_anchor=(1.05,1), loc="upper left", title="Folder names", fontsize=18)

    plt.tight_layout()
    plt.savefig("cluster_plot.png", dpi=150, bbox_inches="tight")
    logger.info("Saved cluster_plot.png")