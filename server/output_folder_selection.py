from pathlib import Path
from tkinter import Tk
from tkinter.filedialog import askdirectory
from add_config_file import load_config, save_config


def choose_output_folder() -> str | None:
    """Open a native OS folder-picker dialog and return the chosen path.

    Used both for the initial library setup (via get_output_folder) and
    for explicitly changing the save location later (the extension's
    "Choose folder" button, via the /change_folder route).

    Must run on the main thread — tkinter dialogs are not safe to open
    from a worker thread, which is why the Flask server is run with
    threaded=False.

    Returns:
        The absolute path to the folder the user selected, or None if
        the dialog was cancelled (askdirectory returns an empty string
        in that case, which this converts to None for a cleaner check
        at call sites).
    """
    root = Tk()
    root.withdraw()
    root.attributes("-topmost",True) # bring dialog to front - it can otherwise open behind other windows
    folder = askdirectory(title="Please choose a folder to save your arxiv papers.")
    root.destroy()
    return folder if folder else None

def get_output_folder() -> str:
    """Get the folder to save the paper library in, prompting if needed.

    Reuses the previously configured folder from config.json if it exists
    and is still a valid directory (e.g. the user hasn't deleted or moved
    it since it was chosen). Otherwise, prompts with a folder-picker
    dialog. If the user cancels that dialog and there's no valid saved
    folder to fall back on, defaults to ~/ArXiv Papers, creating it if
    necessary.

    Whichever folder is ultimately used gets saved to config.json, so this
    function should only ever prompt once per machine under normal use -
    subsequent calls reuse the saved choice silently.

    Returns:
        The absolute path to the folder to use for the paper library.
    """
    config = load_config()

    if "output_folder" in config and Path(config["output_folder"]).is_dir():
        return config["output_folder"]
    
    folder = choose_output_folder()
    if not folder:
        # User cancelled and there's no existing valid output folder saved -
        # fall back to a sensible default rather than leaving base_dir undefined
        folder = str(Path.home()) 
    
    config["output_folder"] = folder
    save_config(config)
    return folder
