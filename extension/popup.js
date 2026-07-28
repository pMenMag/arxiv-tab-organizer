/**
 * Base URL of the local Flask server that performs the actual paper
 * fetching, clustering, and file organization. Must match the port
 * server.py is run with, and must be listed in manifest.json's
 * host_permissions for fetch() calls to it to succeed.
 */
const SERVER_URL = "http://localhost:5000";
 
const statusCard = document.getElementById("status");
const statusText = document.getElementById("status-text");
const exportButton = document.getElementById("export");
const chooseFolderButton = document.getElementById("choose_folder");
const closeTabsButton = document.getElementById("close-tabs");
 
// Tab ids awaiting closure, populated after a successful export and
// cleared once the user clicks "Close Downloaded Tabs" (or starts a
// new export, which supersedes the previous batch).
let pendingTabIdsToClose = [];
 
/**
 * Update the status card's message and visual state.
 * @param {string} text - Message to display.
 * @param {"idle"|"loading"|"success"|"error"} state - Controls the
 *   status card's accent color.
 */
function setStatus(text, state = "idle") {
  statusText.textContent = text;
  statusCard.dataset.state = state;
}
 
function setActionButtonsDisabled(disabled) {
  exportButton.disabled = disabled;
  chooseFolderButton.disabled = disabled;
}
 
function hideCloseTabsButton() {
  closeTabsButton.style.display = "none";
  pendingTabIdsToClose = [];
}
 
function showCloseTabsButton(tabIds) {
  pendingTabIdsToClose = tabIds;
  closeTabsButton.style.display = tabIds.length > 0 ? "flex" : "none";
}
 
/**
 * "Export Arxiv Tabs" button handler.
 *
 * Finds all currently open tabs whose URL is an arXiv PDF page and sends
 * them to the local server's /organize endpoint for fetching, clustering,
 * and downloading. On success, reveals the "Close Downloaded Tabs" button.
 * Closing tabs is a separate, explicit action the user takes afterward.
 *
 * Only matches "/pdf/" URLs, not "/abs/" abstract pages. If a paper is
 * open as an abstract page rather than the PDF view, it will not be
 * detected here.
 */
exportButton.addEventListener("click", async () => {
  hideCloseTabsButton(); // a fresh export supersedes any previous pending batch
 
  const tabs = await chrome.tabs.query({});
  const arxivTabs = tabs
    .filter((t) => /arxiv\.org\/pdf\//.test(t.url))
    .map((t) => ({ id: t.id, url: t.url, title: t.title }));
 
  if (arxivTabs.length === 0) {
    setStatus("No arXiv tabs found.", "error");
    return;
  }
 
  setActionButtonsDisabled(true);
  setStatus(`Organizing ${arxivTabs.length} paper${arxivTabs.length === 1 ? "" : "s"}...`, "loading");
 
  try {
    const response = await fetch(`${SERVER_URL}/organize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tabs: arxivTabs }),
    });
    const result = await response.json();
 
    if (result.status === "success") {
      setStatus(`Done. ${result.count} paper${result.count === 1 ? "" : "s"} saved to ${result.folder}`, "success");
 
      // Tabs that couldn't be matched to a valid arXiv id (per the server's
      // "skipped" list) are excluded, since nothing was actually done with them.
      const skippedUrls = new Set(result.skipped || []);
      const tabIdsToClose = arxivTabs.filter((t) => !skippedUrls.has(t.url)).map((t) => t.id);
      showCloseTabsButton(tabIdsToClose);
    } else {
      // Covers both actual errors (status: "error") and the "nothing new to
      // organize" case, which the server currently also reports as an error.
      setStatus(result.message || "Unknown error occurred.", "error");
    }
  } catch (err) {
    // fetch() itself failed. Most commonly, the local server isn't running.
    setStatus("Couldn't reach the local server. Is it running?", "error");
    console.error("Failed to reach server", err);
  } finally {
    setActionButtonsDisabled(false);
  }
});
 
/**
 * "Close Downloaded Tabs" button handler.
 *
 * Only visible after a successful export. Closes exactly the tabs that
 * were just organized, then hides itself again.
 */
closeTabsButton.addEventListener("click", async () => {
  const count = pendingTabIdsToClose.length;
  closeTabsButton.disabled = true;
 
  try {
    await chrome.tabs.remove(pendingTabIdsToClose);
    setStatus(`${count} tab${count === 1 ? "" : "s"} closed.`, "success");
  } catch (err) {
    setStatus("Couldn't close the tabs — they may already be closed.", "error");
    console.error("Failed to close tabs", err);
  } finally {
    closeTabsButton.disabled = false;
    hideCloseTabsButton();
  }
});
 
/**
 * "Choose folder" button handler.
 *
 * Triggers the server's native OS folder-picker dialog (via /change_folder)
 * and updates the saved library location. Has no effect on papers already
 * downloaded to the previous folder.
 */
chooseFolderButton.addEventListener("click", async () => {
  setActionButtonsDisabled(true);
  setStatus("Choose a folder...", "loading");
 
  try {
    const response = await fetch(`${SERVER_URL}/change_folder`, { method: "POST" });
    const result = await response.json();
 
    if (result.status === "success") {
      setStatus(`Save folder set to: ${result.folder}`, "success");
    } else {
      setStatus("Folder selection cancelled.", "idle");
    }
  } catch (err) {
    setStatus("Couldn't reach the local server. Is it running?", "error");
    console.error("Failed to reach server", err);
  } finally {
    setActionButtonsDisabled(false);
  }
});