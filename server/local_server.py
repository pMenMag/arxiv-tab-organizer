from flask import Flask, jsonify, request
from flask_cors import CORS
from pathlib import Path
import os
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s %(message)s")
logger = logging.getLogger(__name__)

from output_folder_selection import  get_output_folder, choose_output_folder
from arxiv_data_extraction import get_arxiv_metadata, extract_tab_id
from download_and_organize import  download_and_organize, save_metadata_index, separate_new_existing_papers
from cluster_and_label import cluster_and_label_papers, reduce_dimensions
from plot_clusters import plot_clusters
from add_config_file import load_config, save_config

app = Flask(__name__)

# Allows the Chrome extension (a different origin than localhost:5000) to
# make fetch() requests to this server. Applies to all routes with no
# restrictions - acceptable for a local-only dev tool, but would need
# tightening (e.g. specific allowed origins) before exposing this server
# beyond localhost.
CORS(app)

@app.route("/organize",methods=["POST"])
def organize():
    """Handle a request from the extension to organize a batch of arXiv tabs.

    Expects a JSON body of the form {"tabs": [{"id", "url", "title"}, ...]}.
    For each tab, extracts an arXiv id from its URL (skipping and reporting
    any tab that isn't a valid arXiv paper page), fetches metadata for the
    valid ids, separates out which papers are genuinely new versus already
    in the library, and - only if there's at least one new paper - re-runs
    the full clustering/labeling pipeline over the whole library, saves a
    visualization plot, downloads/reorganizes PDFs on disk, and updates
    the metadata index.

    If every requested paper is already in the library, this is treated
    as a (non-fatal) error response, since there's nothing new to do.

    Returns:
        JSON response. On success (200): {"status": "success", "count",
        "skipped", "folder"}. On a client-side problem - no tabs sent, no
        valid arXiv ids found, or nothing new to organize - a 400 response
        with {"status": "error", "message"}. On any unexpected internal
        failure, a 500 response with {"status": "error", "message"}
        containing the exception text.
    """
    try:
        data = request.get_json(silent=True) or {}
        tabs = data.get("tabs",[])

        if not tabs:
            return jsonify({"status": "error", "message": "No tabs received.", "count" : 0, "folder" : "no folder"}), 400

        #Directory to store downloads.
        base_dir = Path(get_output_folder()) / "Arxiv papers"

        arxiv_ids = []
        skipped = []
        for tab in tabs:
            arxiv_id  = extract_tab_id(tab["url"])
            if arxiv_id:
                arxiv_ids.append(arxiv_id)
            else:
                logger.warning(f"The tab {tab['url']} does not correspond to a valid arXiv url.")
                skipped.append(tab["url"])
        
        if not arxiv_ids:
            return jsonify({"status": "error", "message" : "No valid arXiv ID's were found!"}), 400
            
        logger.info(f"Received {len(arxiv_ids)} (of which {len(set(arxiv_ids))} unique) arXiv ID's: {arxiv_ids}")

        #Identify which arXiv Id's correspond to new papers vs. already downloaded papers.
        papers = get_arxiv_metadata(arxiv_ids)
        existing_papers, new_papers = separate_new_existing_papers(papers,base_dir)
        logger.info(f"exist: {len(existing_papers)}, new: {len(new_papers)}")
        if not new_papers:
            logger.warning("There are no new papers.")
            return jsonify({"status" : "error", "message" : "No new paper found. You already have all the papers here!", "count" : 0, "folder" : str(base_dir)}), 400

        #Create clusters and folder names.
        all_papers, all_embeddings = cluster_and_label_papers(existing_papers, new_papers)
        
        #Plot paper clusters for visualization.
        embeddings_2d = reduce_dimensions(all_embeddings, n_components=2)
        plot_clusters(embeddings_2d,all_papers)

        #Download papers.
        download_and_organize(all_papers, base_dir)
        save_metadata_index(all_papers, base_dir)

        return jsonify({"status" : "success", "count" : len(papers), "skipped" : skipped, "folder" : str(base_dir)})
    except Exception as e:
        logger.error(f"Error in /organize: {e}")
        return jsonify({"status" : "error", "message" : str(e)}), 500


@app.route("/change_folder",methods=["POST"])
def change_folder():
    """Handle a request from the extension to change the library's save folder.

    Opens a native OS folder-picker dialog (via choose_output_folder) and,
    if the user selects one, persists it to config.json so future
    /organize requests reuse it without prompting again.

    Returns:
        JSON response. On success (200): {"status": "success", "folder"}.
        If the user cancels the dialog, 200 response with
        {"status": "cancelled"} - the previously saved folder (if any)
        is left unchanged in that case.
    """
    folder = choose_output_folder()
    if not folder:
        return jsonify({"status": "cancelled"}), 200
    
    config = load_config()
    config["output_folder"] = folder
    save_config(config)
    return jsonify({"status" : "success", "folder" : folder})

if __name__ == "__main__":
    # threaded=False: tkinter (the folder picker) and matplotlib's
    # GUI backend must run on the main thread, which Flask's threaded mode
    # doesn't guarantee. This means the server handles one request at a time -
    # acceptable for a single-user local tool, not suitable for concurrent use.
    #
    # use_reloader=False: the debug reloader runs the app in a subprocess,
    # which is itself a separate thread/process context and can interfere
    # with tkinter dialogs. Means code changes require a manual restart
    # instead of auto-reloading.
    app.run(port=5000, debug=os.environ.get("FLASK_DEBUG") == "1", use_reloader=False, threaded=False)