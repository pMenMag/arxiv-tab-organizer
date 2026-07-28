from sentence_transformers import SentenceTransformer
from collections import defaultdict
from dotenv import load_dotenv
import os
import hdbscan
import umap
import numpy as np
import json
import re
from google import genai
from pathlib import Path
from type_defs import Paper
import logging
logger = logging.getLogger(__name__)

# --- Clustering configuration ---
UMAP_N_NEIGHBORS = 4
UMAP_MIN_DIST = 0.0
UMAP_RANDOM_STATE = 42
HDBSCAN_MIN_SAMPLES = 1
HDBSCAN_EPSILON = 0.7
EMBEDDING_MODEL = "all-MiniLM-L6-v2" #A bigger model: "all-mpnet-base-v2"
LLM_MODEL = "gemini-3.1-flash-lite"

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def embed_papers(papers: list[Paper]) -> np.ndarray:
    """Embed papers into a high dimensional semantic space.

    Combines each paper's title, primary category, and abstract into a
    single text representation, then encodes it with a sentence-transformer
    model. Mutates each paper dict in place by adding an "embedding" key.

    Args:
        papers: List of paper metadata dicts, each with "title",
            "primary_category", and "summary" keys.

    Returns:
        A 2D numpy array of shape (len(papers), embedding_dim).
    """
    model = SentenceTransformer(EMBEDDING_MODEL) 
    texts = [f"Title: {p['title']}. ArXiv category: {p['primary_category']}. Abstract: {p['summary']}" for p in papers]
    embeddings = model.encode(texts, show_progress_bar=True)
    for paper, emb in zip(papers,embeddings):
        paper["embedding"] = emb.tolist()
    return embeddings

def reduce_dimensions(embeddings: np.ndarray, n_components: int = 7):
    """Reduce the dimensionality of paper embeddings using UMAP.

    Projects high-dimensional embeddings into a lower-dimensional 
    space (of dimension = n_components) while preserving local 
    neighborhood structure, making density-based clustering (HDBSCAN) 
    more effective downstream. Uses cosine distance, since it better 
    captures semantic similarity between text embeddings than raw euclidean distance.

    Args:
        embeddings: A 2D array of shape (n_papers, embedding_dim), typically
            produced by embed_papers().
        n_components: Number of dimensions to reduce down to. Lower values
            (e.g. 2) are useful for visualization; higher values (e.g. 7)
            tend to preserve more nuance for clustering.

    Returns:
        A 2D array of shape (n_papers, n_components).
    """
    reducer = umap.UMAP(n_components=n_components, 
                        metric='cosine', 
                        n_neighbors=UMAP_N_NEIGHBORS, 
                        min_dist=UMAP_MIN_DIST, 
                        random_state=UMAP_RANDOM_STATE)
    
    return reducer.fit_transform(embeddings)

def cluster_papers(embeddings : np.ndarray, min_cluster_size : int = 3) -> np.ndarray:
    """Create clusters out of the paper embeddings using HDBSCAN.
    
    Reduces the embeddings' dimensionality first (via reduce_dimensions),
    then applies density-based clustering. HDBSCAN automatically determines
    the number of clusters and marks papers that don't fit any dense group
    as noise (cluster label -1), rather than forcing every paper into a
    topic it doesn't really belong to.

    Args:
        embeddings: A 2D array of shape (n_papers, embedding_dim), typically
            produced by embed_papers().
        min_cluster_size: Minimum number of papers required to form a
            cluster. Lower values produce more, smaller, finer-grained
            clusters; higher values merge papers into fewer, broader groups.

    Returns:
        A 1D array of length n_papers, where each value is the cluster id
        assigned to that paper (in the same order as the input embeddings).
        A value of -1 indicates noise (no clear cluster membership).
    """
    reduced_embeddings = reduce_dimensions(embeddings)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, 
                                min_samples=HDBSCAN_MIN_SAMPLES, 
                                cluster_selection_epsilon=HDBSCAN_EPSILON, 
                                cluster_selection_method="eom",
                                metric="euclidean")
    labels = clusterer.fit_predict(reduced_embeddings)
    return labels

def group_by_cluster(labels : np.ndarray, papers : list[Paper]) -> dict[int, list[Paper]]:
    """Group papers by their assigned cluster id
    
    Pairs each paper with its corresponding cluster label by creating 
    a dict keyed by cluster id. This is merely a reorganizing step,
    it does not alter paper's data.
    
    Args:
        labels: 1D array of cluster ids, produced by cluster_papers(). 
            Must be of the same length and in the same order as papers.
        
        papers: List of paper metadata dicts, in the same order used to 
            produce labels.
    Returns:
        dict mapping each cluster id (int, with -1 reserved for noise)
        to the list of papers belonging to that cluster."""
    
    clusters = defaultdict(list)
    for label, paper in zip(labels,papers):
        clusters[label].append(paper)
    return clusters

def label_cluster(papers_in_cluster : list[Paper]) -> str:
    """Assign a folder name to a single cluster of papers using an LLM.
    
    Given a list of papers, create a folder name by
    giving the papers' title and abstract to an LLM.
    If the lenght of the list of papers is 1,
    it skips the LLM call and just uses the paper's 
    "primary_category" as the folder name, since there
    is no common theme across multiple papers to summarize.
    
    Args:
        papers_in_cluster: list of papers belonging to one cluster,
            as produced by group_by_cluster(). Only the first 10 are
            sent to the LLM, to keep the prompt short and the API call cheap.
        
    Returns:
        A short folder-name string (with 2-to-5 words, 
        e.g. "Rational Homotopy Theory") or the paper's 
        primary category (e.g. math_AT) if the cluster 
        contains only a single paper"""
    
    if len(papers_in_cluster) == 1:
        return papers_in_cluster[0]["primary_category"].replace(".","_")

    titles_abstracts = "\n".join(f"- {p['title']}. {p['summary']}" for p in papers_in_cluster[:10])

    prompt = f"""Here are the titles and abstracts of the research papers that were grouped together by topic:
            {titles_abstracts}
    Give a short specific folder name (with 2 to 5 words, no generic words like "research" or "papers") that captures their shared research topic. The name should be the name of a standard research topic. Avoid terms like 'mathematics', 'computer science' or 'physics'.
    Respond with ONLY the folder name, nothing else."""

    response = client.models.generate_content(model=LLM_MODEL, contents=prompt)

    label = response.text.strip()
    return label

def label_all_clusters(clusters : dict[int, list[Paper]]) -> dict[int, str]:
    """Pair all clusters with folder names.
    
    Creates a dict pairing each cluster id with
    the folder name obtained by applying label_cluster()
    to the list of papers corresponding to that cluster id.
    If the cluster id is -1 (the group of papers which do not
    belong to any cluster), then it pairs the id with
    the folder name "misc" instead of using label_cluster().
    Since the papers with this id do not belong to any 
    meaningful cluster, then it does not make sense
    to use an LLM to label their folder name and so they
    are sent to a "miscellaneous" folder.

    Args:
        clusters: dict of clusters, produced by 
        group_by_cluster(). Its keys are cluster id's
        and its values are lists of papers.
    Returns:
        dict mapping each cluster id to the corresponding 
        folder names. Has the same keys as the input 
        clusters dict.
    """
    cluster_labels = {}
    for cluster_id, papers_in_cluster in clusters.items():
        if cluster_id == -1:
            cluster_labels[cluster_id] = "misc"
        else:
            cluster_labels[cluster_id] = label_cluster(papers_in_cluster)
    return cluster_labels

def merge_similar_labels(cluster_labels : dict[int, str]) -> dict[int, str]:
    """Merge cluster labels that represent the same underlying topic.

    HDBSCAN can split what is conceptually one research topic into several
    separate clusters, which then get worded slightly differently by the
    LLM (e.g. "Operadic Homotopy Theory" vs "Operadic Homotopical
    Algebra"). This asks an LLM to identify genuine duplicates among the
    unique label strings and consolidate them under one name, while leaving 
    distinct topics untouched.

    If the LLM's response can't be parsed as valid JSON (e.g. it ignored
    the "respond with only JSON" instruction, or included extra text),
    this fails safe and returns the original, unmerged labels rather than
    raising an error.

    Args:
        cluster_labels: Dict mapping cluster id to its label, as produced
            by label_all_clusters(). May contain duplicate values across
            different keys.

    Returns:
        Dict with the same keys as cluster_labels, but with near-duplicate
        label values replaced by a single canonical label. Unchanged
        (returned as-is) if there were fewer than 2 unique labels to begin
        with, or if the LLM's response couldn't be parsed.
    """
    unique_labels = sorted(set(cluster_labels.values()))

    if len(unique_labels) < 2:
        return cluster_labels

    prompt = f"""The following is a list of folder names representing research topics:
                {json.dumps(unique_labels)}
            Some of them might represent the same underlying research topic, just worded differently (e.g. 'Operadic Homotopy Theory' and 'Operadic Homotopical Algebra' are the same topic). Merge only duplicates, keep distinct topics separate.
            Respond ONLY with a valid JSON object mapping each original folder name to its final (possibly merged) name. Every original name must appear as a key. Names with no duplicates map to themselves.
            Example format: {{'Rational Homotopy Theory' : 'Rational Homotopy Theory', 'Operadic Homotopy Theory' : 'Operadic Homotopy Theory', 'Operadic Homotopical Algebra' : 'Operadic Homotopy Theory'}}"""

    response = client.models.generate_content(model="gemini-3.1-flash-lite", contents=prompt)
    match = re.search(r"\{.*\}", response.text, re.DOTALL)
    if match:
        mapping = json.loads(match.group(0))
        return {cluster_id : mapping.get(label,label) for cluster_id, label in cluster_labels.items()}
    else:
        return cluster_labels

def cluster_and_label_papers(existing_papers : list[Paper], new_papers : list[Paper]) -> tuple[list[Paper], np.ndarray]:
    """Embed new papers and then cluster and label library's papers, old and new combined.

    This is the function that integrates all other
    functions in the clustering pipeline. 
    It embeds only the new papers (reusing cached embeddings for
    existing ones), then re-clusters the entire combined library together
    so that folder assignments stay consistent as the library grows -
    a paper's theme can change between runs if new papers 
    change the clusters.

    Mutates every paper in existing_papers and new_papers in place by
    adding an "embedding" key (new papers only) and a "theme" key (all
    papers).

    Args:
        existing_papers: Papers already in the library, each expected to
            already have an "embedding" key from a previous run.

        new_papers: Newly found papers, not yet embedded or clustered.

    Returns:
        A tuple of:
            - The combined list of existing_papers + new_papers, each with
              an up-to-date "theme" key.
            - The corresponding 2D array of all embeddings, in the same
              order as the returned paper list. Useful for downstream
              visualization (e.g. plot_clusters) without recomputing
              embeddings from each paper's stored list.
    """
    new_embeddings = embed_papers(new_papers)
    if existing_papers:
        existing_embeddings = np.array([p["embedding"] for p in existing_papers])
        if new_papers:
            all_embeddings = np.concatenate([existing_embeddings, new_embeddings])
        else:
            all_embeddings = existing_embeddings
    else:
        all_embeddings = new_embeddings

    all_papers = existing_papers + new_papers 
    
    labels = cluster_papers(all_embeddings)
    clusters = group_by_cluster(labels,all_papers)
    logger.info(f"There are {len(clusters)} clusters.")
    cluster_labels = label_all_clusters(clusters)
    cluster_labels = merge_similar_labels(cluster_labels)

    for label, paper in zip(labels,all_papers): 
        paper["theme"] = cluster_labels[label]

    return all_papers, all_embeddings





