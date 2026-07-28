import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"

def load_config() -> dict:
    """Load the project's local configuration.

    Reads config.json from the project root, if it exists. Currently
    stores a single setting: "output_folder", the user's chosen library
    location (set by get_output_folder / choose_output_folder). Not
    committed to version control, since it reflects a per-machine,
    per-user choice rather than project source.

    Returns:
        The parsed config as a dict, or an empty dict if config.json
        doesn't exist yet (e.g. on first run).
    """
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text())
    return {}

def save_config(config) -> None:
    """Persist the project's local configuration to disk.

    Overwrites config.json entirely with the given dict — this is not an
    incremental update, so callers must pass the full config (typically
    obtained from load_config(), modified, then passed back here) rather
    than just the keys they want to change.

    Args:
        config: The full configuration to write. Currently expected to
            contain an "output_folder" key.

    Returns:
        None. Writes config.json as a side effect.
    """
    CONFIG_PATH.write_text(json.dumps(config, indent=2))