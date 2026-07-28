/**
 * Opens popup.html as a real, persistent window (rather than the default
 * action popup) when the toolbar icon is clicked.
 *
 * If the window is already open, clicking the icon again just refocuses
 * it instead of opening a second copy.
 */

let extensionWindowId = null;

chrome.action.onClicked.addListener(async () => {
  if (extensionWindowId !== null) {
    try {
      await chrome.windows.update(extensionWindowId, { focused: true });
      return;
    } catch (err) {
      // The window was closed some other way (e.g. the user closed it
      // manually). Fall through and open a fresh one.
      extensionWindowId = null;
    }
  }

  const win = await chrome.windows.create({
    url: "popup.html",
    type: "popup",
    width: 350,
    height: 300,
  });
  extensionWindowId = win.id;
});

chrome.windows.onRemoved.addListener((closedId) => {
  if (closedId === extensionWindowId) {
    extensionWindowId = null;
  }
});