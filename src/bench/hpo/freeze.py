"""Freeze of the configuration of a method before the test split (ADR-013, M10).

Decision of the user of 16 October 2026: a method enters phase 0 (watermark, execution, detection
and metrics on the L1 test split) and the attacks only after its **freeze**, which is possible
if:

- the selection is the final one on L1+L2 (``hpo/selected_L1L2/``) for every (model, language);
- the thresholds of the selected configuration are final (``provisional: false``, levels L1+L2);
- the grid ``configs/hpo/<method>.yaml`` is the one used by the selection (same candidates).

The record ``freeze/<method>.json`` is the proof that the choices were made before looking at the
test split: date, commit (in the manifest), selected configuration and sha256 of selection and
threshold per cell, hash of the grid. After the freeze ``calibrate`` and ``tune`` refuse the
method, unless ``hpo.allow_frozen_override`` is set (a deviation to record), and the stages on
the test split use the frozen configuration (:func:`selected_hash`, called by the
``CellPlanner``).

Attributes:
    FINAL_LEVELS: Levels of the final thresholds and selection.
    MAIN_KEY_ID: Main key (SPEC §9.6); the key ``k2`` exists only for T3.1 (ADR-014 §3).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import ConfigDict, Field

from bench.domain.errors import ConfigError
from bench.domain.models import FrozenModel
from bench.store.artifact_store import ArtifactStore
from bench.store.hashing import sha256_bytes
from bench.store.refs import ArtifactRef

FINAL_LEVELS: tuple[str, ...] = ("L1", "L2")
MAIN_KEY_ID = "k1"


class FrozenCell(FrozenModel):
    """Frozen configuration of a (model, language) pair.

    Attributes:
        model_id: Identifier of the generator model (for example ``qwen25_coder_7b``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        label: Label of the configuration for the post-hoc methods of the registry (phase P6 of
            ``PIPELINE_metodo.md``, the specification of the MultiMark library: several
            configurations per (model, language), for example ``prudent`` and
            ``high_capacity``); ``None`` for the other methods.
        not_applicable: Whether the method does not support the language.
        config_hash: Hash of the frozen configuration.
        hparams: Hyperparameters of the frozen configuration.
        selected_sha256: sha256 of the selection artifact (``hpo/selected_L1L2/``), from its
            manifest.
        threshold: Final detection threshold of the configuration (1% FPR on L1+L2 dev).
        threshold_sha256: sha256 of the threshold artifact, from its manifest.
        constraint_satisfied: Whether the selected configuration meets the Pass@1 constraint.
    """

    model_id: str
    language: str
    label: str | None = None
    not_applicable: bool = False
    config_hash: str | None = None
    hparams: dict[str, Any] = Field(default_factory=dict)
    selected_sha256: str | None = None
    threshold: float | None = None
    threshold_sha256: str | None = None
    constraint_satisfied: bool | None = None


class FreezeRecord(FrozenModel):
    """Freeze of a method: the choices that hold for the test split.

    Attributes:
        method: Name of the frozen method.
        frozen_at: Time of the freeze.
        levels: Levels of thresholds and selection.
        grid_sha256: sha256 of ``configs/hpo/<method>.yaml`` at the time of the freeze.
        candidate_hashes: Configuration hashes of the candidates.
        cells: One frozen configuration per (model, language), or per label for the
            post-hoc methods.
        library_commit: Post-hoc methods of the registry only (P6, ADR-019): commit of the
            library.
        library_patches_sha256: Post-hoc methods only: sha256 of the patch files of the patched
            copy.
        files_sha256: Post-hoc methods only: sha256 of the configuration files (paths relative to
            ``configs/``).
        aggregated_sha256: Post-hoc methods only: sha256 of the thresholds of the aggregated
            detection (paths relative to the artifacts).
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", protected_namespaces=(), ser_json_inf_nan="strings"
    )

    method: str
    frozen_at: datetime
    levels: list[str]
    grid_sha256: str | None
    candidate_hashes: list[str]
    cells: list[FrozenCell]
    library_commit: str | None = None
    library_patches_sha256: str | None = None
    files_sha256: dict[str, str] = Field(default_factory=dict)
    aggregated_sha256: dict[str, str] = Field(default_factory=dict)

    def cell(
        self, model_id: str, language: str, config_hash: str | None = None
    ) -> FrozenCell | None:
        """Returns the frozen cell of a (model, language) pair.

        Args:
            model_id: Identifier of the generator model of the cell.
            language: Language of the cell (for example ``python``).
            config_hash: Configuration to look for, for registries with several configurations;
                ``None`` returns the first cell of the pair.

        Returns:
            The cell, or ``None`` if there is none.
        """
        for c in self.cells_for(model_id, language):
            if config_hash is None or c.config_hash == config_hash:
                return c
        return None

    def cells_for(self, model_id: str, language: str) -> list[FrozenCell]:
        """Returns the frozen cells of a (model, language) pair, in the order of the record.

        Args:
            model_id: Identifier of the generator model of the cell.
            language: Language of the cell (for example ``python``).

        Returns:
            The cells of the pair.
        """
        return [c for c in self.cells if c.model_id == model_id and c.language == language]


def freeze_ref(method: str, key_id: str = MAIN_KEY_ID) -> ArtifactRef:
    """Returns the reference of the freeze record of a method.

    Args:
        method: Name of the method (for example ``multimark``).
        key_id: Watermark key; with a key other than ``k1`` the record of the thresholds of that key
            (``freeze/<method>.<key_id>.json``, T3.1).

    Returns:
        The reference of the record.
    """
    if key_id == MAIN_KEY_ID:
        return ArtifactRef.of("freeze", f"freeze/{method}.json")
    return ArtifactRef.of(f"freeze_{key_id}", f"freeze/{method}.{key_id}.json")


def load_freeze(
    store: ArtifactStore, method: str, key_id: str = MAIN_KEY_ID
) -> FreezeRecord | None:
    """Reads the freeze record of a method.

    Args:
        store: Artifact store that holds the freeze records.
        method: Name of the method (for example ``multimark``).
        key_id: Watermark key of the record (``k1`` main key, ``k2`` for T3.1).

    Returns:
        The record, or ``None`` if the method (for that key) is not frozen.
    """
    ref = freeze_ref(method, key_id)
    if not store.exists(ref):
        return None
    return store.read_model(ref, FreezeRecord)


def data_sha256(store: ArtifactStore, ref: ArtifactRef) -> str | None:
    """Returns the sha256 of the data of an artifact, from its manifest.

    Args:
        store: Artifact store that holds the artifact.
        ref: Reference of the artifact whose manifest is read.

    Returns:
        The sha256, or ``None`` without a manifest.
    """
    manifest = store.read_manifest(ref)
    return manifest.data_sha256 if manifest is not None else None


def file_sha256(path: Any) -> str | None:
    """Returns the sha256 of a configuration file.

    Args:
        path: Path of the configuration file to hash.

    Returns:
        The sha256, or ``None`` if the file does not exist.
    """
    try:
        with open(path, "rb") as handle:
            return sha256_bytes(handle.read())
    except FileNotFoundError:
        return None


def ensure_not_frozen(
    store: ArtifactStore, method: str, stage: str, override: bool, key_id: str = MAIN_KEY_ID
) -> bool:
    """Refuses a stage that would change the thresholds or the selection of a frozen method.

    Args:
        store: Artifact store that holds the freeze records.
        method: Name of the method the stage would change.
        stage: Name of the stage, used in the error message.
        override: Value of ``hpo.allow_frozen_override``.
        key_id: Key of the freeze record.

    Returns:
        ``True`` if the method is frozen and the stage goes on because of ``override`` (to be
        recorded in the manifest and in ``docs/deviations.md``), ``False`` if it is not frozen.

    Raises:
        ConfigError: If the method is frozen and ``override`` is false.
    """
    record = load_freeze(store, method, key_id)
    if record is None:
        return False
    if not override:
        raise ConfigError(
            f"{method} was frozen on {record.frozen_at:%Y-%m-%d} "
            f"({freeze_ref(method, key_id).path}): "
            f"stage {stage} would change its thresholds or selection. Any change is a deviation: "
            "rerun with hpo.allow_frozen_override=true only after recording it in "
            "docs/deviations.md"
        )
    return True


def selected_hash(store: ArtifactStore, method: str, model_id: str, language: str) -> str | None:
    """Returns the hash of the frozen configuration of a (method, model, language) triple.

    Args:
        store: Artifact store that holds the freeze records.
        method: Name of the frozen method.
        model_id: Identifier of the generator model of the cell.
        language: Language of the cell (for example ``python``).

    Returns:
        The hash, or ``None`` if the language is not applicable for the method.

    Raises:
        ConfigError: If the method is not frozen or the cell is missing from the freeze record.
    """
    record = load_freeze(store, method)
    if record is None:
        raise ConfigError(
            f"{method} is not frozen: the test split needs the final configuration. "
            f"Run `python scripts/freeze_method.py {method}` first (ADR-013)"
        )
    cell = record.cell(model_id, language)
    if cell is None:
        raise ConfigError(f"{method}: {model_id} {language} is not in freeze/{method}.json")
    return None if cell.not_applicable else cell.config_hash
