"""Model persistence: save/load versioned model bundles."""

from mlforge.registry.bundle import ModelBundle, latest_bundle_path, load_bundle, save_bundle

__all__ = ["ModelBundle", "load_bundle", "save_bundle", "latest_bundle_path"]
