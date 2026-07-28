# ArXiv Tab Organizer

A Chrome extension and a local Python server that finds your open arXiv paper
tabs, downloads the PDFs, and automatically sorts them into topic folders
using sentence embeddings, unsupervised clustering, and an LLM to name each
folder.

<p align="center">
  <img src="example_cluster_plot.png" width="480" alt="Cluster visualization example" />
  <br />
  <em>Example of papers automatically grouped by topic and labeled by an LLM. Each color is one auto-generated folder.</em>
</p>

## How it works

```
Chrome extension (popup.js)
        │  finds open arXiv tabs, sends URLs
        ▼
Local Flask server (local_server.py)
        │  sets up local server that receives URLs
        ▼
arXiv API (arxiv_data_extraction.py)
        |  extracts arXiv IDs, fetches metadata
        ▼
Clustering pipeline (cluster_and_label.py)
        │  1. embed papers (sentence-transformers)
        │  2. reduce dimensions (UMAP)
        │  3. cluster (HDBSCAN)
        │  4. label each cluster (Gemini)
        │  5. merge near-duplicate labels (Gemini)
        ▼
File organizer (download_and_organize.py)
        │  download PDFs, sort into theme folders,
        │  move files if a paper's theme changed
        ▼
Your paper library, organized by topic
```

Every run re-clusters your **entire** library (not just newly added papers),
so folder assignments stay coherent as the collection grows - a paper's
folder can change if new papers change clustering.

## Setup

### 1. Get a free Gemini API key
Sign up at [aistudio.google.com](https://aistudio.google.com) and create an
API key (no credit card required).

### 2. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/arxiv-tab-organizer.git
cd arxiv-tab-organizer
```

### 3. Set up the Python server
```bash
cd server
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate      # Mac/Linux
pip install -r requirements.txt
```

Create a `.env` file in the project root (not inside `server/`) and write your Gemini API key:
```
GEMINI_API_KEY=your-key-here
```

### 4. Load the Chrome extension
1. Go to `chrome://extensions`
2. Enable **Developer mode**
3. Click **Load unpacked** and select the `extension/` folder

### 5. Run the server
```bash
cd server
python local_server.py
```
Leave this running in a terminal while you use the extension.

## Usage

1. Open some arXiv paper tabs (PDF view, e.g. `arxiv.org/pdf/2401.12345`).
2. Click the extension icon, then **Export Arxiv Tabs**.
3. On first run, you'll be asked to choose a folder to save your library in
   (remembered for future runs - use **Choose folder** to change it later).
4. Papers are downloaded, organized into topic folders, and (optionally,
   with confirmation) their tabs are closed.

## Project structure

```
arxiv-tab-organizer/
├── extension/                          # Chrome extension (manifest, popup UI)
|   ├── manifest.json                   # extension config, permissions
│   ├── popup.html                      # popup UI
|   ├── popup.css                       # popup css style
│   ├── popup.js                        # tab detection, server calls, tab closing     
|   └── background.js                   # service worker to open window 
├── server/                             # Flask server + clustering pipeline 
│   ├── local_server.py                 # Flask routes
│   ├── arxiv_data_extraction.py        # arXiv API
│   ├── cluster_and_label.py            # embeddings, clustering, LLM labeling
|   ├── output_folder_selection.py      # folder selection
|   ├── download_and_organize.py        # download     
│   ├── plot_clusters.py                # cluster visualization
│   ├── type_defs.py                    # shared data types
│   └── tests/
|   |   └── test_pipeline.py            # pytest unit tests
├── .env                                # API key (not committed)
└── config.json                         # chosen save folder (not committed)
```

## Known limitations

- Only detects tabs on arXiv's `/pdf/` URL pattern, not `/abs/` abstract pages.
- Does not detect article PDFs from other websites.
- Re-clustering the whole library on every run means labeling cost/time
  scales with total library size, not just newly added papers.
- The Flask server runs single-threaded (`threaded=False`) since the native
  folder picker and cluster plotting require the main thread - one request
  is handled at a time. Reloader deactivated (`use_reloader=False`) for the same reason. 
- Clustering quality depends on library size; HDBSCAN needs a reasonable
  number of papers (dozens+) to find stable, meaningful topic groups.

## Tech stack

Chrome Extension (Manifest V3) · Flask · sentence-transformers · UMAP ·
HDBSCAN · Google Gemini API · matplotlib
