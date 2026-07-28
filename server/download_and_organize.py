import time
import re
import requests
import json
import shutil
from pathlib import Path
from type_defs import Paper
import logging
logger = logging.getLogger(__name__)

def separate_new_existing_papers(papers : list[Paper], base_dir : str | Path) -> tuple[list[Paper],list[Paper]]:
    """Split a list of papers into ones already in the library and ones that aren't.

    Reads the library's index.json (if it exists) and compares each given
    paper's id against the id's already recorded there. This lets the
    caller avoid redundant work (re-embedding, re-downloading) for papers
    that were already processed in a previous run.

    Args:
        papers: Papers fetched from the arXiv API for the current batch of
            tabs, to be checked against the existing library.
        base_dir: Root folder of the paper library, expected to contain
            (or not yet contain) an "index.json" file.

    Returns:
        A tuple of:
            - existing_papers: The full previously-saved records (from
              index.json) for any paper whose id was already in the
              library. Note these come from the index, not from the
              'papers' argument, so they include fields like "embedding"
              and "theme" that a freshly-fetched paper wouldn't have yet.
            - new_papers: The entries from 'papers' whose id was not found
              in the library. If index.json doesn't exist yet, all input
              papers are treated as new.
    """
    base_folder = Path(base_dir)
    index_path = base_folder / "index.json"

    existing_papers = []
    if index_path.exists():
        existing_papers = json.loads(index_path.read_text())

    existing_ids = {p["id"] for p in existing_papers}
    new_papers = [p for p in papers if p["id"] not in existing_ids]

    return existing_papers, new_papers

def sanitize_file_name(file_name : str , max_length : int = 100) -> str:
    """Make a string safe to use as a file or folder name.

    Replaces characters that are invalid (or reserved) in Windows/Mac/Linux
    file paths with underscores, trims leading/trailing whitespace, and
    truncates to a maximum length. Used for both paper titles (which can
    contain arbitrary punctuation) and theme labels used as folder names.

    Args:
        file_name: The raw string to sanitize (e.g. a paper title or
            cluster theme label).
        max_length: Maximum number of characters to keep. Prevents
            overly long filenames from very long paper titles.

    Returns:
        A sanitized string safe to use as a file or folder name component.
        Note this does not add a file extension - callers are responsible
        for appending one (e.g. ".pdf") separately.
    """
    clean_name = re.sub(r'[><"\\|:/?*!\x00-\x1f]','_',file_name)
    clean_name = clean_name[:max_length].strip().rstrip('. ')
    return clean_name

def find_existing_file(base_dir : str | Path, paper_id : str) -> Path | None:
    """Find a paper's PDF file anywhere within the library, regardless of theme.

    Searches recursively through every theme subfolder under base_dir for
    a file whose name starts with the given paper id, stopping at the
    first match. This lets download_and_organize() detect that a paper
    already has a file saved under a *previous* theme, so it can be moved
    to its new theme folder instead of being re-downloaded.

    Args:
        base_dir: Root folder of the paper library to search within.
        paper_id: The sanitized paper id used as the filename prefix
            (e.g. "2401_12345" or "math_0312147"), matching the format
            produced by sanitize_file_name() in download_and_organize().

    Returns:
        The Path to the first matching PDF file found, or None if the
        paper has no existing file anywhere in the library.
    """
    for pdf_file in Path(base_dir).rglob(f"{paper_id}_*.pdf"):
        return pdf_file
    return None

def remove_empty_folders(base_dir : str | Path) -> None:
    """Delete any top-level theme folders that no longer contain files.

    Called after download_and_organize() moves papers between theme
    folders (when a paper's cluster assignment changes between runs),
    which can leave a folder's original theme subfolder empty. Only
    checks folders directly under base_dir - does not recurse into
    nested subfolders, since the library's structure is expected to be
    flat (one level of theme folders, each containing PDFs directly).

    Args:
        base_dir: Root folder of the paper library to clean up.

    Returns:
        None. Deletes empty folders as a side effect and logs each
        removal.
    """
    for folder in Path(base_dir).iterdir():
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
            logger.info(f"Removed empty folder: {folder.name}")

def download_and_organize(papers : list[Paper], base_dir : str | Path) -> None:
    """Ensure every paper's PDF exists in the correct theme folder.

    For each paper, determines its target folder from paper["theme"] and
    checks three cases, in order:
      1. The correctly-placed file already exists -> skip, nothing to do.
      2. A file for this paper exists elsewhere in the library (under a
         previous theme) -> move it to the correct folder rather than
         re-downloading.
      3. No existing file anywhere -> download the PDF fresh from
         paper["paper_url"].

    After processing all papers, removes any theme folders left empty by
    step 2's moves. Downloads are rate-limited with a short delay between
    each to stay well within arXiv's usage policy, and each PDF is
    validated (Content-Type header + file signature) before being saved,
    to avoid silently saving an HTML error page as if it were a PDF.

    Args:
        papers: Papers to ensure are downloaded and correctly organized.
            Each must have "id", "title", "theme", and "paper_url" keys.
        base_dir: Root folder of the paper library. Created if it doesn't
            already exist.

    Returns:
        None. Downloads, moves, and deletes files as side effects, and
        logs progress (downloads, moves, skips, warnings, failures) for
        each paper.
    """
    base_folder = Path(base_dir)
    base_folder.mkdir(parents= True, exist_ok = True)

    for paper in papers:
        theme = paper["theme"]
        folder = base_folder / sanitize_file_name(theme)
        folder.mkdir(parents = True, exist_ok = True)

        clean_title = sanitize_file_name(paper["title"])
        clean_id = sanitize_file_name(paper["id"])
        filename = f"{clean_id}_{clean_title}.pdf"
        filepath = folder / filename

        if filepath.exists():
            logger.info(f"Already exists, skipping: {filepath.name}")
            continue

        existing_file = find_existing_file(base_dir, clean_id)

        if existing_file:
            logger.info(f"Moving file {existing_file.name}: {existing_file.parent.name} -> {folder.name}")
            shutil.move(str(existing_file),str(filepath))
        else:
            logger.info(f"Downloading: {paper['title']}")
            try:
                response = requests.get(paper["paper_url"],timeout=30)
                response.raise_for_status()

                content_type = response.headers.get("Content-type","")
                if "application/pdf" not in content_type:
                    logger.warning(f"Warning: {paper['id']} did not return a PDF (got {content_type}). Skipping.")
                    continue
                if not response.content.startswith(b"%PDF"):
                    logger.warning(f"Warning: {paper['id']} does not look like a real PDF. Skipping.")
                    continue

                filepath.write_bytes(response.content)
                logger.info(f"Saved to: {filepath}")
            except requests.RequestException as e:
                logger.error(f"Failed to download {paper['id']}: {e}")
        
        time.sleep(1)
    remove_empty_folders(base_dir)

def save_metadata_index(papers : list[Paper], base_dir : str | Path) -> None:
    """Save (or update) the library's persistent metadata index.

    Merges the given papers into index.json: new papers (not yet in the
    index) are added in full, while papers that already exist have only
    their "theme" field refreshed, in case re-clustering moved them to a
    different folder since the last run. All other fields on an existing
    entry are left untouched.

    This is the counterpart to separate_new_existing_papers(), which reads
    this same index.json to determine which papers are new.

    Args:
        papers: The full, up-to-date list of papers to merge into the
            index. Typically the combined existing + new papers returned
            by cluster_and_label_papers(), so every paper's "theme" field
            reflects the latest clustering run.
        base_dir: Root folder of the paper library. Created if it doesn't
            already exist. index.json is written directly inside it.

    Returns:
        None. Writes index.json as a side effect and logs how many papers
        were newly added versus how many are in the library in total.
    """
    base_folder = Path(base_dir)
    base_folder.mkdir(parents=True, exist_ok=True)
    index_path = base_folder / "index.json"

    existing = []
    if index_path.exists():
        existing = json.loads(index_path.read_text())

    existing_by_id = {p["id"]: p for p in existing}
    
    for p in papers:
        if p["id"] in existing_by_id:
            old_theme = existing_by_id[p["id"]]["theme"]
            if old_theme != p["theme"]:
                existing_by_id[p["id"]]["theme"] = p["theme"]
        else:
            existing_by_id[p["id"]] = p 

    all_papers = list(existing_by_id.values())
    index_path.write_text(json.dumps(all_papers, indent=2))

    n_existing_papers = len(existing)
    n_all_papers = len(all_papers)
    logger.info(f"Index updated: {n_all_papers - n_existing_papers} new papers. {n_all_papers} in total.")

