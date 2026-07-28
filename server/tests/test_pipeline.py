"""Unit tests for pure and filesystem-isolated helper functions.

Run with:  pytest
(from inside the server/ folder, with the venv active)

These target functions that are either fully pure (no I/O at all) or that
touch the filesystem in a way that can be safely isolated using pytest's
tmp_path fixture. Functions that depend on the network (get_arxiv_metadata),
an LLM API (label_cluster, merge_similar_labels), or a heavyweight ML model
(embed_papers) are intentionally not covered here.
"""

import json
import numpy as np

import pytest

from local_server import extract_tab_id
from download_and_organize import sanitize_file_name, separate_new_existing_papers
from cluster_and_label import group_by_cluster


# --------------------------------------------------------------------
# extract_tab_id - pure regex logic, no I/O
# --------------------------------------------------------------------

class TestExtractTabId:
    def test_current_format(self):
        url = "https://arxiv.org/pdf/2401.12345"
        assert extract_tab_id(url) == "2401.12345"

    def test_old_format_with_category(self):
        url = "https://arxiv.org/pdf/math/0312147"
        assert extract_tab_id(url) == "math/0312147"

    def test_old_format_with_subcategory(self):
        url = "https://arxiv.org/pdf/math.CO/0312147"
        assert extract_tab_id(url) == "math.CO/0312147"

    def test_non_arxiv_url_returns_none(self):
        url = "https://google.com"
        assert extract_tab_id(url) is None

    def test_arxiv_listing_page_returns_none(self):
        url = "https://arxiv.org/list/cs.LG/2024"
        assert extract_tab_id(url) is None


# --------------------------------------------------------------------
# sanitize_file_name - pure string manipulation, no I/O
# --------------------------------------------------------------------

class TestSanitizeFileName:
    def test_removes_invalid_characters(self):
        result = sanitize_file_name('Title: With/Invalid*Chars?')
        assert not any(c in result for c in '><"\\|:/?*!')

    def test_strips_whitespace(self):
        result = sanitize_file_name('   Some Title   ')
        assert result == "Some Title"

    def test_truncates_to_max_length(self):
        long_title = "A" * 200
        result = sanitize_file_name(long_title, max_length=50)
        assert len(result) <= 50

    def test_preserves_normal_title(self):
        result = sanitize_file_name("Attention Is All You Need")
        assert result == "Attention Is All You Need"


# --------------------------------------------------------------------
# group_by_cluster - pure data regrouping, no I/O
# --------------------------------------------------------------------

class TestGroupByCluster:
    def test_groups_papers_by_label(self):
        papers = [
            {"id": "1", "title": "Paper A"},
            {"id": "2", "title": "Paper B"},
            {"id": "3", "title": "Paper C"},
        ]
        labels = np.array([0, 0, 1])

        clusters = group_by_cluster(labels, papers)

        assert len(clusters[0]) == 2
        assert len(clusters[1]) == 1
        assert clusters[0][0]["id"] == "1"
        assert clusters[0][1]["id"] == "2"
        assert clusters[1][0]["id"] == "3"

    def test_noise_cluster_grouped_under_minus_one(self):
        papers = [{"id": "1", "title": "Paper A"}]
        labels = [-1]

        clusters = group_by_cluster(labels, papers)

        assert -1 in clusters
        assert clusters[-1][0]["id"] == "1"

    def test_empty_input(self):
        clusters = group_by_cluster([], [])
        assert len(clusters) == 0


# ---------------------------------------------------------------------------
# separate_new_existing_papers - touches the filesystem, isolated via tmp_path
# ---------------------------------------------------------------------------

class TestSeparateNewExistingPapers:
    def test_no_index_file_yet(self, tmp_path):
        # tmp_path is an empty temporary directory, no index.json exists.
        incoming_papers = [{"id": "2401.12345", "title": "Some Paper"}]

        existing, new = separate_new_existing_papers(incoming_papers, tmp_path)

        assert existing == []
        assert new == incoming_papers

    def test_some_papers_already_indexed(self, tmp_path):
        index_data = [
            {"id": "2401.12345", "title": "Old Paper", "theme": "Rational Homotopy Theory"}
        ]
        (tmp_path / "index.json").write_text(json.dumps(index_data))

        incoming_papers = [
            {"id": "2401.12345", "title": "Old Paper"},   # already indexed
            {"id": "2402.67890", "title": "New Paper"},     # not indexed
        ]

        existing, new = separate_new_existing_papers(incoming_papers, tmp_path)

        assert len(existing) == 1
        assert existing[0]["id"] == "2401.12345"
        assert len(new) == 1
        assert new[0]["id"] == "2402.67890"

    def test_all_papers_already_indexed(self, tmp_path):
        index_data = [
            {"id": "2401.12345", "title": "Old Paper", "theme": "diffusion-models"}
        ]
        (tmp_path / "index.json").write_text(json.dumps(index_data))

        incoming_papers = [{"id": "2401.12345", "title": "Old Paper"}]

        existing, new = separate_new_existing_papers(incoming_papers, tmp_path)

        assert len(existing) == 1
        assert new == []

    def test_existing_papers_returned_from_index_not_input(self, tmp_path):
        # existing_papers should reflect the FULL index record (including
        # fields like "theme" and "embedding") even if the input 'papers'
        # list only has partial data (e.g. freshly fetched, pre-clustering).
        index_data = [
            {
                "id": "2401.12345",
                "title": "Old Paper",
                "theme": "Rational Homotopy Theory",
                "embedding": [0.1, 0.2, 0.3],
            }
        ]
        (tmp_path / "index.json").write_text(json.dumps(index_data))

        incoming_papers = [{"id": "2401.12345", "title": "Old Paper"}]  # no theme/embedding

        existing, new = separate_new_existing_papers(incoming_papers, tmp_path)

        assert existing[0]["theme"] == "Rational Homotopy Theory"
        assert "embedding" in existing[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
