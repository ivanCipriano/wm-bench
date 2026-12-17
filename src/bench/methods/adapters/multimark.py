"""Adapter of ``multimark`` and the base shared with ``mcss`` (phase P2 of PIPELINE_metodo.md).

``PIPELINE_metodo.md`` is the specification of the MultiMark library; P1–P8 are its phases and
v1.x.y its versions; § numbers without a document refer to it. MD numbers are the deviations from
the MCSS paper listed in ``docs/audit/mcss.md``; D numbers are rows of ``docs/deviations.md``;
lettered decisions (decision J…) are those of ``PIPELINE_metodo.md``.

Both methods are profiles of the same library ``multimark`` (submodule ``third_party/multimark``,
copy ``build/patched/multimark`` without patches). They are post-hoc (``CodeEmbedder``): they mark
the extracted code of the baseline samples and detect with the expected message. Audit:
``docs/audit/multimark.md`` and ``docs/audit/mcss.md``.

- **Hyperparameters** (§3.11, protocol names → library names, 1:1): ``t``, ``linking``,
  ``mask``, ``canonical``, ``names.variant``, ``names.proposer``, ``names.include_params``,
  ``channels``, ``names.module_level``, ``code.matrix``, ``names.single_letter``,
  ``names.bits_per_name``, ``canonical.same_kind`` (library a4e6972, PIPELINE_metodo.md v1.3.2),
  ``canonical.natural_forms``, ``names.suffix_by_type`` (library 0664817,
  PIPELINE_metodo.md v1.3.9, MD29 and MD30),
  ``voting``, ``channel_weights``.
  - ``canonical.natural_forms`` and ``names.suffix_by_type`` enter the native hyperparameters
    (and the ``config_hash``) only when different from ``off``: with the options off, the hashes
    computed with the same library commit stay the earlier ones and the library uses its
    defaults.
  - For ``multimark`` only: ``mcss`` fixes them to ``off`` (``FIXED``) and refuses any other
    value.
  - A configuration gives only the keys that change with respect to the profile of the method
    (``PROFILE``); the others stay those of the profile.
  - ``message_bits`` = 24 is fixed by the adapter.
  - ``registry_seed`` = ``global_seed`` goes to the shim for the decoys of the registry
    (§3.10.1) but does **not** enter the ``config_hash`` (§3.11).
  - ``names.proposer=neural`` (library b2b6c18, P3, MD31): for ``multimark`` only (``mcss``
    fixes it to ``static``) and only with ``names.variant`` V2 or V2b. The names model is
    ``NEURAL_MODEL`` of the model catalog (``Qwen/Qwen2.5-Coder-1.5B-Instruct``, decision J of
    PIPELINE_metodo.md v1.3.13). Only with the neural proposer the native hyperparameters also have
    ``names_neural_model`` (repository and snapshot) and ``names_neural_dtype``, which enter the
    ``config_hash``, and ``names_neural_path`` (local snapshot passed to ``NeuralProposer``),
    ``names_neural_cache`` (on-disk cache of the answers, shared by the configurations) and
    ``names_neural_library`` (commit of the library, for the cache key), which do not: with
    ``static`` the hashes stay the earlier ones. ``names.proposer`` already existed.
  - With the neural proposer the embedding runs on GPU (``gpu_for_embed``, ``embed_device``);
    the detection does not (the bit is read from the name).
- **Message** (§3.7): 24 bits, ``derive_seed(global_seed, "<method>-msg", problem_key,
  language, model_id, sample_index)``, as ``mcgmark.message_bits``.
  - For the positives the message goes to the shim in the embedding item and stays in the
    marked sample (``expected_message``).
  - For the negatives it comes from their identifiers (``message_for``).
- **Embedding statuses** (§3.9): ``OK`` if N ≥ B, ``PARTIAL`` if 0 < N < B, ``FAILED``
  otherwise.
  - ``PARTIAL`` is a positive in every respect, so the marked code is the one of the shim.
  - With ``FAILED`` the code stays the one of the baseline, as for ACW.
- **Detection** (§3.10):
  - main score: ``-log10 P[Bin(N, 1/2) ≥ A]`` with ``N_reg = 1``;
  - secondary scores ``nreg16``, ``nreg1024`` (registry of decoys) and ``decode``
    (``bits_correct / 24``);
  - ``bits_correct`` from ``extra`` (ADR-017 §1);
  - ``decoded_message`` = open decoding.

Attributes:
    MESSAGE_BITS: Bits of the message (§3.7, §0.3): 24 against the 12 of MCGMark (D1).
    CHOICES: Allowed values (§3.11), copied from the library (``multimark.config``) so that
        bench-core does not import it; ``tests/unit/test_posthoc_adapters.py`` compares them
        with those of the library.
    NATIVE_NAMES: Protocol names → fields of ``multimark.config.Config`` (1:1, §3.11).
    NOT_HASHED: Native keys that do not enter the ``config_hash`` (§3.11): the global seed is
        constant; the path of the names model, the cache folder and the library commit depend on
        the machine or are already in the hash (the commit).
    NEURAL_MODEL: Model of the neural proposer (P3, decision J of PIPELINE_metodo.md v1.3.13):
        key of
        ``models_catalog``.
    PROPOSER_VARIANTS: Name variants that use the proposer (V0, V1 and V1b do not).
    OMITTED_WHEN_OFF: Options of library 0664817 (MD29, MD30): in the native hyperparameters
        only when not ``off``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import EmbedStatus, WorkerOp

from bench.config.schema import ModelSpec
from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.domain.ids import config_hash, derive_seed
from bench.domain.models import CodeSample
from bench.methods.base import CodeEmbedder, Detector, EmbedRun
from bench.methods.worker_client import WorkerRun
from bench.registry import METHODS

MESSAGE_BITS = 24
CHOICES: dict[str, tuple[Any, ...]] = {
    "t": (0, 2, 4, 8),
    "linking": ("function_channel", "function_single_run", "positional"),
    "mask": ("on", "off"),
    "canonical": ("kind", "paper"),
    "names.variant": ("V0", "V1", "V1b", "V2", "V2b"),
    "names.proposer": ("static", "neural"),
    "names.include_params": (False, True),
    "channels": ("mcss8", "extended", "extended+str"),
    "names.module_level": (False, True),
    "code.matrix": ("random", "dmin4"),
    "names.single_letter": ("exclude", "extend_except_loop", "extend_all"),
    "names.bits_per_name": (1, 2),
    "canonical.same_kind": ("off", "binding_order"),
    "canonical.natural_forms": ("off", "const_left", "const_left_zero"),
    "names.suffix_by_type": ("off", "on"),
    "voting": ("simple", "weighted", "weighted_erasure"),
}
NATIVE_NAMES: dict[str, str] = {
    "t": "t",
    "linking": "linking",
    "mask": "mask",
    "canonical": "canonical",
    "names.variant": "names_variant",
    "names.proposer": "names_proposer",
    "names.include_params": "names_include_params",
    "channels": "channels",
    "names.module_level": "names_module_level",
    "code.matrix": "code_matrix",
    "names.single_letter": "names_single_letter",
    "names.bits_per_name": "names_bits_per_name",
    "canonical.same_kind": "canonical_same_kind",
    "canonical.natural_forms": "canonical_natural_forms",
    "names.suffix_by_type": "names_suffix_by_type",
    "voting": "voting",
    "channel_weights": "channel_weights",
}
NOT_HASHED = ("registry_seed", "names_neural_path", "names_neural_cache", "names_neural_library")
NEURAL_MODEL = "qwen25_coder_1p5b"
PROPOSER_VARIANTS = ("V2", "V2b")
OMITTED_WHEN_OFF = ("canonical.natural_forms", "names.suffix_by_type")


def flatten(hp: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flattens nested keys into dotted keys.

    ``{"names": {"variant": "V2"}}`` → ``{"names.variant": "V2"}``: the YAML configurations may
    use nested or dotted keys.

    Args:
        hp: Hyperparameters of a configuration, with nested or dotted keys.
        prefix: Prefix of the keys, used by the recursion.

    Returns:
        The flat hyperparameters.
    """
    out: dict[str, Any] = {}
    for key, value in hp.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def message_bits(
    global_seed: int,
    method: str,
    problem_key: str,
    language: str,
    model_id: str,
    index: int | None,
) -> str:
    """Derives the expected 24-bit message (§3.7), also for the negatives, from their ids.

    Args:
        global_seed: Global seed of the benchmark.
        method: Name of the method in the seed (``mcss`` or ``multimark``).
        problem_key: Key of the problem of the code.
        language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).
        model_id: Identifier of the generator model; for a negative, the model of the cell.
        index: Index of the sample within its problem, or ``None`` for a negative.

    Returns:
        The message as a string of 24 bits.
    """
    value = derive_seed(global_seed, f"{method}-msg", problem_key, language, model_id, index)
    return format(value % (2**MESSAGE_BITS), f"0{MESSAGE_BITS}b")


class PosthocMultibitAdapter(CodeEmbedder, Detector):
    """Base of ``mcss`` and ``multimark``: same library, different profiles (``PROFILE``).

    Attributes:
        gpu_for_embed: Whether the embedding may use the GPU: only with
            ``names.proposer=neural`` (``embed_device``).
        secondary_scores: Name of each secondary score → its field in the ``extra`` of the
            detection (registry of 16 and 1024 decoys, decoding accuracy).
        PROFILE: Hyperparameters of the profile of the method.
        FIXED: Keys that the method does not let change (the value must be the one of the
            profile).
    """

    family: ClassVar[MethodFamily] = MethodFamily.POST_HOC
    gpu_for_embed: ClassVar[bool] = False
    gpu_for_detect: ClassVar[bool] = False
    message_bits: ClassVar[int | None] = MESSAGE_BITS
    secondary_scores: ClassVar[dict[str, str]] = {
        "nreg16": "score_nreg16",
        "nreg1024": "score_nreg1024",
        "decode": "score_decode",
    }
    PROFILE: ClassVar[dict[str, Any]] = {}
    FIXED: ClassVar[tuple[str, ...]] = ()

    _embed_messages: dict[str, str | None] | None = None

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native ones (§3.11).

        The keys of ``hp`` replace those of the profile; the result is validated.

        Args:
            hp: Protocol hyperparameters (only the keys that differ from the profile).

        Returns:
            The native hyperparameters, with ``message_bits``, ``registry_seed`` and, with the
            neural proposer, the ``names_neural_*`` keys.

        Raises:
            ConfigError: If a key is unknown, a value is not allowed, a constraint between keys
                is violated, ``voting`` other than ``simple`` has no ``channel_weights``,
                ``channel_weights`` is not a path, or the neural model is missing.
        """
        given = flatten(hp)
        unknown = sorted(set(given) - set(NATIVE_NAMES))
        if unknown:
            raise ConfigError(f"{self.name}: unknown hyperparameters {unknown}")
        merged = {**self.PROFILE, **given}
        self._check_choices(merged)
        neural = merged["names.proposer"] == "neural"
        weights = merged.get("channel_weights")
        if merged["voting"] != "simple" and not weights:
            raise ConfigError(f"{self.name}: voting={merged['voting']} needs channel_weights")
        if weights is not None and not isinstance(weights, str):
            raise ConfigError(f"{self.name}: channel_weights must be a JSON file path")
        native: dict[str, Any] = {
            NATIVE_NAMES[k]: merged.get(k)
            for k in NATIVE_NAMES
            if not (k in OMITTED_WHEN_OFF and merged[k] == "off")
        }
        native["message_bits"] = MESSAGE_BITS
        native["registry_seed"] = int(self.cfg.global_seed)
        if neural:
            spec = self.neural_model()
            native["names_neural_model"] = f"{spec.hf_repo}@{spec.snapshot}"
            native["names_neural_dtype"] = spec.dtype
            native["names_neural_path"] = str(spec.path)
            native["names_neural_cache"] = str(self.neural_cache_dir())
            native["names_neural_library"] = self.source_commit()
        return native

    def _check_choices(self, merged: dict[str, Any]) -> None:
        """Checks the allowed values and the constraints between keys (§3.11, MD27–MD31).

        Args:
            merged: Hyperparameters of the profile with those of the configuration.

        Raises:
            ConfigError: At the first value or constraint that is not respected.
        """
        for key, allowed in CHOICES.items():
            value = merged[key]
            ok = value in allowed and (isinstance(value, bool) == isinstance(allowed[0], bool))
            if not ok:
                raise ConfigError(f"{self.name}: {key} must be one of {list(allowed)}: {value!r}")
        if merged["names.bits_per_name"] != 1 and merged["names.variant"] != "V2":
            raise ConfigError(f"{self.name}: names.bits_per_name=2 requires names.variant=V2")
        if merged["canonical.same_kind"] != "off" and merged["canonical"] != "kind":
            raise ConfigError(f"{self.name}: canonical.same_kind requires canonical=kind")
        for key in self.FIXED:
            if merged[key] != self.PROFILE[key]:
                raise ConfigError(f"{self.name}: {key} is fixed to {self.PROFILE[key]!r}")
        for key in OMITTED_WHEN_OFF:
            if merged[key] != "off" and merged["canonical"] != "kind":
                raise ConfigError(f"{self.name}: {key} requires canonical=kind")
        if (
            merged["names.proposer"] == "neural"
            and merged["names.variant"] not in PROPOSER_VARIANTS
        ):
            raise ConfigError(f"{self.name}: names.proposer=neural requires names.variant V2/V2b")

    def neural_model(self) -> ModelSpec:
        """Returns the model of the neural proposer from the catalog (``NEURAL_MODEL``).

        Raises:
            ConfigError: If the model is not in ``models_catalog``.
        """
        spec = self.cfg.models_catalog.get(NEURAL_MODEL)
        if spec is None:
            raise ConfigError(
                f"{self.name}: names.proposer=neural needs {NEURAL_MODEL} in models_catalog"
            )
        return spec

    def neural_cache_dir(self) -> Path:
        """Returns the on-disk cache of the answers of the names model (shim, ``neural_cache.py``).

        A single cache serves all the configurations, because its key contains batch, model,
        prompt and generation parameters.
        """
        return Path(self.cfg.paths.artifacts) / "_cache" / "multimark_neural_names"

    def embed_device(self, hp: dict[str, Any]) -> str:
        """Returns the embedding device: ``cuda:0`` with the neural proposer, otherwise ``cpu``."""
        neural = {**self.PROFILE, **flatten(hp)}["names.proposer"] == "neural"
        return "cuda:0" if neural else "cpu"

    def config_hash(self, hp: dict[str, Any]) -> str:
        """Hashes the native hyperparameters except ``NOT_HASHED`` (§3.11), plus contract, commit.

        Args:
            hp: Configuration of the method with the protocol names.

        Returns:
            The configuration hash.
        """
        native = {k: v for k, v in self.to_native_hparams(hp).items() if k not in NOT_HASHED}
        return config_hash(native, self.source_commit())

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Returns the expected message of an item (see :func:`message_bits`)."""
        return message_bits(
            self.cfg.global_seed, self.name, problem_key, language, model.model_id, index
        )

    def _parent_message(self, model: ModelSpec, parent: CodeSample) -> str | None:
        """Returns the expected message of a baseline sample to be marked."""
        return self.message_for(
            model, parent.problem_key, str(parent.language), parent.sample_index
        )

    def run_worker(self, request: WorkerRequest, items: Sequence[WorkerItem]) -> WorkerRun:
        """Runs the worker, adding the message of the sample to the embedding items.

        ``CodeEmbedder`` does not put it there.

        Args:
            request: Request to the worker, built by :meth:`build_request`.
            items: Items of the request, one per baseline sample.

        Returns:
            The run of the worker.
        """
        if request.op == WorkerOp.EMBED and self._embed_messages is not None:
            messages = self._embed_messages
            items = [dataclasses.replace(it, expected_message=messages[it.item_id]) for it in items]
        return super().run_worker(request, items)

    def embed_from_code(
        self,
        samples: Sequence[CodeSample],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        run_dir: Path,
        device: str = "cpu",
    ) -> EmbedRun:
        """Marks the code of baseline samples, as ``CodeEmbedder.embed_from_code`` does.

        In addition, the marked samples carry the expected message and the ``PARTIAL``
        embeddings also take the code of the shim (§3.9: they are positives). With the neural
        proposer the worker uses the GPU (``embed_device``). Samples without a worker result
        (unsupported language: ``NOT_APPLICABLE``) get no message.

        Args:
            samples: Baseline samples whose code is marked.
            hp: Configuration of the method with the protocol names.
            model: Generator model of the samples, used for the expected messages.
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Device, replaced by ``embed_device`` when that is not the CPU.

        Returns:
            The run, with the updated samples.
        """
        if self.embed_device(hp) != "cpu":
            device = self.embed_device(hp)
        self._embed_messages = {s.sample_id: self._parent_message(model, s) for s in samples}
        try:
            run = super().embed_from_code(samples, hp, model, key_id, run_dir, device)
        finally:
            self._embed_messages = None
        found = {r.item_id: r for r in run.worker.results} if run.worker is not None else {}
        out: list[CodeSample] = []
        for parent, sample in zip(samples, run.samples, strict=True):
            result = found.get(parent.sample_id)
            if result is None:
                out.append(sample)
                continue
            update: dict[str, Any] = {"expected_message": self._parent_message(model, parent)}
            if result.status == EmbedStatus.PARTIAL:
                update["code"] = result.code if result.code is not None else parent.code
            out.append(sample.model_copy(update=update))
        return dataclasses.replace(run, samples=out)

    def bits_correct(self, result: WorkerResult) -> int | None:
        """Returns the correct bits of the message from the open decoding (§3.10).

        The value is ``extra["bits_correct"]``; with an ambiguous decoding, the bits decided by
        the vote (decision L of §7).

        Args:
            result: Result of the worker for one detected code.

        Returns:
            The number of correct bits, or ``None`` if the status is not ``OK`` or the value is
            missing.
        """
        if result.status != "OK":
            return None
        value = (result.extra or {}).get("bits_correct")
        return None if value is None else int(value)


@METHODS.register("multimark")
class MultimarkAdapter(PosthocMultibitAdapter):
    """MultiMark, base configuration (§0.1, §3.11; static proposer, neural from P3).

    Attributes:
        gpu_for_embed: ``True``, used only with ``names.proposer=neural`` (``embed_device``).
        PROFILE: Hyperparameters of the profile. Notes on some of them:

            - ``names.proposer``: ``neural`` in P3 (MD31), two points of the P3 round;
            - ``names.include_params``: decision C (closed on 13 November);
            - ``names.module_level``: decision O, closed with ``True`` (PIPELINE_metodo.md v1.3.1);
            - ``code.matrix``: MD18, passed the check of §3.8;
            - ``names.single_letter``: decision R in P5;
            - ``names.bits_per_name``: MD27, 2 only in the ablation (PIPELINE_metodo.md v1.3.2);
            - ``canonical.same_kind``: MD28, ``binding_order`` only in the ablation
              (PIPELINE_metodo.md v1.3.2);
            - ``canonical.natural_forms``: MD29, ``const_left`` / ``const_left_zero`` in round
              4 (PIPELINE_metodo.md v1.3.9);
            - ``names.suffix_by_type``: MD30 (PIPELINE_metodo.md v1.3.9).
    """

    name: ClassVar[str] = "multimark"
    gpu_for_embed: ClassVar[bool] = True
    PROFILE: ClassVar[dict[str, Any]] = {
        "t": 2,
        "linking": "function_channel",
        "mask": "on",
        "canonical": "kind",
        "names.variant": "V2",
        "names.proposer": "static",
        "names.include_params": False,
        "channels": "extended",
        "names.module_level": True,
        "code.matrix": "dmin4",
        "names.single_letter": "exclude",
        "names.bits_per_name": 1,
        "canonical.same_kind": "off",
        "canonical.natural_forms": "off",
        "names.suffix_by_type": "off",
        "voting": "simple",
        "channel_weights": None,
    }
