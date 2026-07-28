import feedparser
import re
from type_defs import Paper

def extract_tab_id(url : str) -> str | None:
    """Extract an arXiv paper id from a tab's URL, if it is one.

    Handles both current-format ids (e.g. "2401.12345") and old-format 
    ids (e.g. "math/0312147"). Tries the current-format pattern first; 
    only if that search finds nothing does it try the old-format pattern. 
    Returns None for URLs that aren't arXiv paper pages at all, so callers 
    can filter those out.

    Args:
        url: A tab's URL, as reported by chrome.tabs.query() and passed
            through the /organize request body.

    Returns:
        The extracted arXiv id as a string, or None if no id could be
        found in the URL.
    """
    match = re.search(r"(\d{4}\.\d{4,5})",url)
    if match:
        return match.group(1)
    match = re.search(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})",url)
    if match:
        return match.group(1)
    return None

def get_arxiv_metadata(arxiv_ids : list[str]) -> list[Paper]:
    """Fetch metadata for a batch of arXiv papers from the arXiv API.

    Queries the arXiv API's id_list endpoint once for the entire batch
    (rather than one request per id), explicitly passing max_results
    to override the API's default of 10 results, which would otherwise
    silently truncate larger batches.

    Note: the API can silently drop individual ids from the response
    (e.g. malformed, withdrawn, or duplicate ids) without raising an
    error — the returned list may be shorter than arxiv_ids. Callers
    that need every id accounted for should compare lengths or ids
    afterward.

    Args:
        arxiv_ids: arXiv paper ids, in either current format
            ("2401.12345") or old format ("math/0312147"), as extracted
            by extract_tab_id().

    Returns:
        A list of paper metadata dicts (see the Paper type), one per
        id that the API successfully returned. Not necessarily in the
        same order as arxiv_ids, and not guaranteed to be the same
        length.
    """
    id_list = ",".join(arxiv_ids)
    url = f"http://export.arxiv.org/api/query?id_list={id_list}&max_results={len(arxiv_ids)}"

    feed = feedparser.parse(url)

    papers = []
    for entry in feed.entries:
        papers.append(
            { "id" : entry.id.split("/abs/")[-1],
              "title" : entry.title,
              "summary" : entry.summary.strip().replace("\n"," "),
              "authors" : [a.name for a in entry.authors],
              "categories" : [t.term for t in entry.tags],
              "primary_category" : entry.arxiv_primary_category["term"],
              "paper_url" : next(l.href for l in entry.links if l.type == "application/pdf") 
            }
        )
    
    return papers