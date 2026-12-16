"""References to the artifacts, relative to the ``artifacts/`` root.

Attributes:
    MANIFEST_SUFFIX: Suffix of the manifest file next to each data file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

MANIFEST_SUFFIX = ".manifest.json"


@dataclass(frozen=True)
class ArtifactRef:
    """Reference to an artifact.

    Attributes:
        kind: Kind of artifact (``"problems"``, ``"baseline"``, ...); it gives the stage that
            produces it.
        path: Path relative to the root of the artifacts, with ``/`` as separator.
    """

    kind: str
    path: PurePosixPath

    def __post_init__(self) -> None:
        """Validates the reference and stores ``path`` as a ``PurePosixPath``.

        Raises:
            ValueError: If ``kind`` is empty, if ``path`` is absolute, empty or contains
                ``..``, or if it is a manifest.
        """
        path = PurePosixPath(self.path)
        if not self.kind:
            raise ValueError("ArtifactRef.kind must not be empty")
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"ArtifactRef.path must be relative and inside the root: {path}")
        if path.name.endswith(MANIFEST_SUFFIX):
            raise ValueError(f"ArtifactRef.path must not be a manifest: {path}")
        object.__setattr__(self, "path", path)

    def manifest_path(self) -> PurePosixPath:
        """Returns the path of the associated manifest: ``<file>.manifest.json``."""
        return self.path.with_name(self.path.name + MANIFEST_SUFFIX)

    @classmethod
    def of(cls, kind: str, path: str) -> ArtifactRef:
        """Builds a reference from a path string.

        Args:
            kind: Kind of artifact.
            path: Path relative to the root of the artifacts.

        Returns:
            The reference.
        """
        return cls(kind, PurePosixPath(path))
