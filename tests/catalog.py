"""Restore the saved notebook extraction and use an isolated Qdrant snapshot."""

from contextlib import closing, contextmanager
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from src.config import settings
from src.retrieval.catalog import load_legacy_catalog as load_catalog
from src.retrieval.qdrant import open_client


@contextmanager
def catalog_snapshot():
    """Run the graph against the original vectors without locking the project store."""
    with TemporaryDirectory() as directory:
        storage = copytree(settings.QDRANT_PATH, Path(directory) / "qdrant")
        with closing(open_client(storage)) as client:
            yield load_catalog(client)
