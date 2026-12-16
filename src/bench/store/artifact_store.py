"""Repository of the artifacts: the only access point to data and manifests (SPEC §7.11).

Write protocol (atomic with respect to crashes):

1. the previous manifest, if any, is deleted, so an artifact being rewritten is never
   "complete";
2. the data are written to a temporary file in the same folder, with ``fsync``, and renamed
   with ``os.replace``;
3. the manifest is written in the same way, with ``status=complete``, the SHA-256 and the size
   of the data.

An artifact exists only if the file is there, the manifest is ``complete`` and the size
matches.

Attributes:
    logger: Logger of the module.
    M: Type of a Pydantic model read with ``read_model``.
    WRITE_ROOT_ENV: Environment variable with the folder outside which nothing is written
        (smoke test, ``scripts/chains.py --smoke``); empty: no limit.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd
import pyarrow.parquet as pq
from pydantic import BaseModel

from bench.domain.errors import ConfigError, MissingInputError
from bench.store.hashing import sha256_file
from bench.store.manifest import Manifest
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

WRITE_ROOT_ENV = "WMB_WRITE_ROOT"


def _fsync_dir(directory: Path) -> None:
    """Syncs a folder, so that a rename in it is persistent; it does nothing outside POSIX.

    On Windows a folder cannot be opened.

    Args:
        directory: Folder to sync.
    """
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ArtifactStore:
    """Reads and writes the artifacts under a root.

    Attributes:
        root: Root of the artifacts (``paths.artifacts``).
        producers: Map ``kind`` → name of the stage that produces it, used in the messages of
            ``MissingInputError``.
    """

    def __init__(self, root: Path, producers: dict[str, str] | None = None) -> None:
        """Initializes the store.

        Args:
            root: Root of the artifacts (``paths.artifacts``).
            producers: Map ``kind`` → name of the stage that produces it, used in the messages
                of ``MissingInputError``.
        """
        self.root = root
        self.producers = dict(producers or {})

    def path_of(self, ref: ArtifactRef) -> Path:
        """Returns the absolute path of the data file of an artifact."""
        return self.root.joinpath(*ref.path.parts)

    def manifest_of(self, ref: ArtifactRef) -> Path:
        """Returns the absolute path of the manifest of an artifact."""
        return self.root.joinpath(*ref.manifest_path().parts)

    def read_manifest(self, ref: ArtifactRef) -> Manifest | None:
        """Reads the manifest of an artifact.

        Args:
            ref: Reference of the artifact.

        Returns:
            The manifest, or ``None`` if it is missing or cannot be read (with a warning).
        """
        path = self.manifest_of(ref)
        if not path.is_file():
            return None
        try:
            return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("unreadable manifest %s: %s", path, exc)
            return None

    def exists(self, ref: ArtifactRef) -> bool:
        """Tells whether an artifact exists.

        Args:
            ref: Reference of the artifact.

        Returns:
            ``True`` if the data file and a ``complete`` manifest exist and the size matches.
        """
        data = self.path_of(ref)
        if not data.is_file():
            return False
        manifest = self.read_manifest(ref)
        return (
            manifest is not None
            and manifest.status == "complete"
            and manifest.data_size == data.stat().st_size
        )

    def verify(self, ref: ArtifactRef) -> bool:
        """Tells whether an artifact exists, like ``exists``, also recomputing the SHA-256.

        Args:
            ref: Reference of the artifact.

        Returns:
            ``True`` if the artifact exists and the SHA-256 of the data matches the manifest.
        """
        if not self.exists(ref):
            return False
        manifest = self.read_manifest(ref)
        return manifest is not None and manifest.data_sha256 == sha256_file(self.path_of(ref))

    def count_rows(self, ref: ArtifactRef) -> int | None:
        """Returns the real number of rows of a Parquet file, from its metadata.

        Args:
            ref: Reference of the artifact.

        Returns:
            The number of rows, or ``None`` for other formats or a missing file.
        """
        path = self.path_of(ref)
        if path.suffix != ".parquet" or not path.is_file():
            return None
        return int(pq.ParquetFile(path).metadata.num_rows)

    def _require(self, ref: ArtifactRef) -> Path:
        """Returns the data path of an artifact that must exist.

        Args:
            ref: Reference of the artifact.

        Returns:
            The path of the data file.

        Raises:
            MissingInputError: If the artifact does not exist (or is not complete).
        """
        if not self.exists(ref):
            raise MissingInputError(str(ref.path), self.producers.get(ref.kind))
        return self.path_of(ref)

    def _check_write(self, path: Path) -> None:
        """Checks that a path can be written; see ``_check_write_static``."""
        ArtifactStore._check_write_static(path)

    @staticmethod
    def _check_write_static(path: Path) -> None:
        """Checks that a path is under ``WMB_WRITE_ROOT``, when it is set (smoke test).

        Args:
            path: Path to write.

        Raises:
            ConfigError: If ``path`` is outside ``WMB_WRITE_ROOT`` (the real artifacts are not
                touched: decision of the user of 30 October 2026).
        """
        allowed = os.environ.get(WRITE_ROOT_ENV, "").strip()
        if allowed and not Path(path).resolve().is_relative_to(Path(allowed).resolve()):
            raise ConfigError(f"refusing to write {path}: outside {WRITE_ROOT_ENV}={allowed}")

    def _atomic_write(
        self, ref: ArtifactRef, writer: Callable[[Path], None], manifest: Manifest
    ) -> Manifest:
        """Writes the data and the manifest of an artifact with the atomic protocol.

        The temporary file is opened with ``"r+b"`` for the ``fsync``, because on Windows
        ``fsync`` needs write access.

        Args:
            ref: Reference of the artifact.
            writer: Function that writes the data to a given path.
            manifest: Manifest to complete with kind, status, hash, size and end time.

        Returns:
            The final manifest.
        """
        data_path = self.path_of(ref)
        self._check_write(data_path)
        manifest_path = self.manifest_of(ref)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.unlink(missing_ok=True)

        tmp = data_path.with_name(f".{data_path.name}.tmp-{uuid.uuid4().hex}")
        try:
            writer(tmp)
            with open(tmp, "r+b") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, data_path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        _fsync_dir(data_path.parent)

        final = manifest.model_copy(
            update={
                "kind": ref.kind,
                "status": "complete",
                "data_sha256": sha256_file(data_path),
                "data_size": data_path.stat().st_size,
                "finished_at": manifest.finished_at or datetime.now(UTC),
            }
        )
        self._write_text_atomic(manifest_path, final.model_dump_json(indent=2))
        return final

    def mark_superseded(self, ref: ArtifactRef, info: dict[str, Any]) -> Manifest:
        """Marks a complete artifact as superseded, with data and status unchanged.

        ``info`` goes into ``extra["superseded"]`` of the manifest. The reports use only the
        current cells.

        Args:
            ref: Reference of the artifact.
            info: Information on what supersedes it.

        Returns:
            The updated manifest.

        Raises:
            MissingInputError: If the artifact is missing or incomplete.
        """
        self._require(ref)
        manifest = self.read_manifest(ref)
        assert manifest is not None
        final = manifest.model_copy(update={"extra": {**manifest.extra, "superseded": info}})
        self._write_text_atomic(self.manifest_of(ref), final.model_dump_json(indent=2))
        return final

    @staticmethod
    def _write_text_atomic(path: Path, text: str) -> None:
        """Writes a text file atomically (temporary file, ``fsync``, ``os.replace``), with LF.

        Args:
            path: File to write.
            text: Content.
        """
        ArtifactStore._check_write_static(path)
        tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
        _fsync_dir(path.parent)

    def write_table(self, ref: ArtifactRef, df: pd.DataFrame, manifest: Manifest) -> Manifest:
        """Writes a Parquet table and its manifest.

        Args:
            ref: Reference of the artifact.
            df: Table to write, without the index.
            manifest: Manifest to complete.

        Returns:
            The final manifest.
        """
        return self._atomic_write(ref, lambda p: df.to_parquet(p, index=False), manifest)

    def write_model(self, ref: ArtifactRef, obj: BaseModel, manifest: Manifest) -> Manifest:
        """Writes a Pydantic model as JSON and its manifest.

        Args:
            ref: Reference of the artifact.
            obj: Model to write.
            manifest: Manifest to complete.

        Returns:
            The final manifest.
        """

        def writer(path: Path) -> None:
            """Writes the model as indented JSON."""
            path.write_text(obj.model_dump_json(indent=2), encoding="utf-8")

        return self._atomic_write(ref, writer, manifest)

    def read_table(self, ref: ArtifactRef) -> pd.DataFrame:
        """Reads a Parquet table.

        Args:
            ref: Reference of the artifact.

        Returns:
            The table.

        Raises:
            MissingInputError: If the artifact does not exist (or is not complete).
        """
        return pd.read_parquet(self._require(ref))

    def read_model(self, ref: ArtifactRef, cls: type[M]) -> M:
        """Reads a Pydantic model written with ``write_model``.

        Args:
            ref: Reference of the artifact.
            cls: Class of the model.

        Returns:
            The model.

        Raises:
            MissingInputError: If the artifact does not exist (or is not complete).
        """
        return cls.model_validate(json.loads(self._require(ref).read_text(encoding="utf-8")))
