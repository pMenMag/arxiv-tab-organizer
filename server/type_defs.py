"""Shared data types used across the arxiv organizer pipeline."""

from typing import TypedDict


class Paper(TypedDict):
    """Metadata and derived data for a single arXiv paper.

    Fields are populated progressively as a paper moves through the
    pipeline: id/title/summary/authors/categories/primary_category/paper_url
    come from get_arxiv_metadata(); embedding is added by embed_papers();
    theme is added by cluster_and_label_papers().
    """
    id: str
    title: str
    summary: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    paper_url: str
    theme: str          # added later in the pipeline
    embedding: list[float]  # added later in the pipeline