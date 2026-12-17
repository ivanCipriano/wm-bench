"""Adapters of the methods (SPEC §7.2; ADR-008).

``MethodAdapter`` is the common Template Method: it builds the ``WorkerRequest`` and the items,
calls the worker through ``WorkerClient``, checks I1 and normalizes the statuses. The subclasses
declare capabilities and the translation of the hyperparameters (from the audit, SPEC §9.0). For
the unsupported languages the adapter does **not** call the worker: it produces
``NOT_APPLICABLE`` rows (SPEC §7.2).

Attributes:
    logger: Logger of the module.
    KEY_MODULUS: Modulus of the secret keys (SPEC §9.6).
    EMBED_COLUMNS: Additional columns of the marked samples (besides ``CodeSample``), ``None``
        when the method does not measure them: eligible sites used and generated tokens
        (MCGMark); iterations of the loop, retries for watermark strength and for correctness,
        example tests run (PromptMark).
"""

from __future__ import annotations

import dataclasses
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from bench_contracts import SCHEMA_VERSION, WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus, WorkerOp

from bench.config.builder import repo_root
from bench.config.schema import ExperimentConfig, MethodConfig, ModelSpec
from bench.domain.enums import Language, MethodFamily, Source
from bench.domain.errors import ConfigError
from bench.domain.ids import config_hash, derive_seed, sample_id
from bench.domain.models import CodeSample, Problem
from bench.generation.code_extractor import CodeExtractor, FencedCodeExtractor
from bench.generation.hf_generator import generation_seed
from bench.generation.prompt_builder import PromptBuilder
from bench.methods.worker_client import MethodSource, WorkerClient, WorkerRun

logger = logging.getLogger(__name__)

KEY_MODULUS = 2**31


def merge_runs(runs: Sequence[WorkerRun]) -> WorkerRun:
    """Merges several worker runs (decoding groups, D40) into one.

    D numbers, here and below, are rows of ``docs/deviations.md``.

    Args:
        runs: Runs of the worker, at least one.

    Returns:
        The single run itself, or a run with all the results, the summed counters, the log of
        the first run and the merged ``extra``.
    """
    if len(runs) == 1:
        return runs[0]
    extra: dict[str, Any] = {}
    for run in runs:
        extra.update(run.extra)
    return WorkerRun(
        results=[r for run in runs for r in run.results],
        missing=sum(run.missing for run in runs),
        attempts=sum(run.attempts for run in runs),
        log_path=runs[0].log_path,
        extra=extra,
    )


@dataclass(frozen=True)
class EmbedRun:
    """Marked samples of an ``embed_from_prompts`` call and diagnostics of the worker.

    Attributes:
        samples: Marked samples, one per baseline sample or per generated sample.
        worker: Run of the worker, or ``None`` if it was not called.
        native_hparams: Native hyperparameters sent to the worker, recorded in the manifest.
        request: Request to the worker as a dictionary, or ``None``.
        metrics: Embedding measures per sample (order of ``samples``), columns
            ``EMBED_COLUMNS``.
        replayed_from: Candidates rebuilt from a trajectory (PromptMark, ADR-009): hash of the
            trajectory.
    """

    samples: list[CodeSample]
    worker: WorkerRun | None
    native_hparams: dict[str, Any]
    request: dict[str, Any] | None
    metrics: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    replayed_from: str | None = None


EMBED_COLUMNS = (
    "n_sites",
    "n_generated_tokens",
    "n_iterations",
    "n_retries_watermark",
    "n_retries_correctness",
    "n_example_tests",
)


class MethodAdapter(ABC):
    """Adapter of a method (SPEC §7.2).

    Attributes:
        name: Name of the method in the registry (for example ``multimark``).
        family: Family of the method (logits, prompt or post-hoc).
        gpu_for_embed: Whether the embedding needs a GPU.
        gpu_for_detect: Whether the detection needs a GPU.
        secrets: Names of the secrets passed to the worker.
        method_cfg: Static configuration of the method (``configs/method/<name>.yaml``).
        cfg: Configuration of the experiment (global seed, prompts, decoding).
        worker: Client that runs the worker processes in the environment of the method.
    """

    name: ClassVar[str]
    family: ClassVar[MethodFamily]
    gpu_for_embed: ClassVar[bool]
    gpu_for_detect: ClassVar[bool]
    secrets: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self, method_cfg: MethodConfig, cfg: ExperimentConfig, worker: WorkerClient
    ) -> None:
        """Initializes the adapter.

        Args:
            method_cfg: Static configuration of the method (``configs/method/<name>.yaml``).
            cfg: Configuration of the experiment (global seed, prompts, decoding).
            worker: Client that runs the worker processes in the environment of the method.

        Raises:
            ConfigError: If ``method_cfg`` belongs to another method.
        """
        if method_cfg.name != self.name:
            raise ConfigError(f"adapter {self.name} got config of {method_cfg.name}")
        self.method_cfg = method_cfg
        self.cfg = cfg
        self.worker = worker

    @property
    def supported_languages(self) -> frozenset[Language]:
        """Supported languages (audit); all of them if the configuration does not restrict them."""
        langs = self.method_cfg.supported_languages
        return frozenset(Language) if langs is None else frozenset(langs)

    def supports(self, language: Language | str) -> bool:
        """Tells whether the method applies to a language."""
        return Language(str(language)) in self.supported_languages

    @property
    def env_name(self) -> str:
        """Environment of the worker (``configs/envs/envs.yaml``)."""
        return self.method_cfg.env

    def source(self) -> MethodSource:
        """Returns the patched copy of the method and the folder to put in ``PYTHONPATH``."""
        root = repo_root() / self.method_cfg.patched_dir
        sub = self.method_cfg.patched_subdir
        return MethodSource(pythonpath=root / sub if sub else root, root=root)

    def source_commit(self) -> str:
        """Returns the submodule commit of the patched copy of the method.

        Returns:
            The commit, read from ``build/patched/<method>.source_commit``.

        Raises:
            ConfigError: If the patched copy does not exist (``scripts/apply_patches.sh``); for
                ``mcss`` the message names the copy shared with multimark.
        """
        path = Path(f"{self.source().root}.source_commit")
        if not path.is_file():
            copy = self.source().root.name
            raise ConfigError(f"{path} not found: run scripts/apply_patches.sh {copy}")
        return path.read_text(encoding="utf-8").strip()

    def default_hparams(self) -> dict[str, Any]:
        """Returns the default configuration (protocol names), used until the HPO."""
        return dict(self.method_cfg.default_hparams)

    @abstractmethod
    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native names of the repository (from the audit).

        Args:
            hp: Configuration of the method with the protocol names.

        Returns:
            The native hyperparameters.
        """

    def config_hash(self, hp: dict[str, Any]) -> str:
        """Hashes the effective configuration (native hyperparameters + contract + commit).

        Args:
            hp: Configuration of the method with the protocol names.

        Returns:
            The configuration hash.
        """
        return config_hash(self.to_native_hparams(hp), self.source_commit())

    def twin_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Returns the hyperparameters that matter for the twin baseline (by default all of them).

        The methods with hyperparameters that act only on the watermark drop them, so that every
        configuration uses the same twin (MCGMark: ``outlier_scale``, D32).

        Args:
            hp: Configuration of the method with the protocol names.

        Returns:
            The hyperparameters of the twin.
        """
        return dict(hp)

    def key(self, key_id: str) -> int:
        """Derives the secret key (SPEC §9.6).

        Args:
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).

        Returns:
            ``derive_seed(global_seed, "wm-key", method, key_id)`` modulo ``2**31``.
        """
        return derive_seed(self.cfg.global_seed, "wm-key", self.name, key_id) % KEY_MODULUS

    def build_request(
        self,
        op: str,
        model: ModelSpec,
        hp: dict[str, Any],
        key_id: str,
        decoding: dict[str, Any],
        system_prompt: str,
        run_dir: Path,
        device: str,
    ) -> WorkerRequest:
        """Builds the ``WorkerRequest``, with stable paths in ``run_dir`` (for resuming).

        Args:
            op: Operation of the worker (``WorkerOp.EMBED`` or ``WorkerOp.DETECT``).
            model: Specification of the model loaded by the worker (paths, snapshot).
            hp: Configuration of the method with the protocol names.
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            decoding: Decoding parameters passed to the worker (temperature, ``top_p``, tokens).
            system_prompt: Text of the system prompt given to the generator.
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Torch device of the worker (for example ``cuda:0`` or ``cpu``).

        Returns:
            The request.
        """
        return WorkerRequest(
            schema_version=SCHEMA_VERSION,
            op=op,
            method=self.name,
            model_id=model.model_id,
            model_path=str(model.path),
            tokenizer_path=str(model.tokenizer_path),
            hparams=self.to_native_hparams(hp),
            key=self.key(key_id),
            key_id=key_id,
            decoding=dict(decoding),
            system_prompt=system_prompt,
            items_path=str(run_dir / "items.jsonl"),
            output_path=str(run_dir / "results.jsonl"),
            device=device,
            log_path=str(run_dir / "worker.log"),
        )

    def run_worker(self, request: WorkerRequest, items: Sequence[WorkerItem]) -> WorkerRun:
        """Calls the worker of the method (Template Method, common step).

        Args:
            request: Request to the worker, built by :meth:`build_request`.
            items: Items to process: prompts to generate or codes to mark or detect.

        Returns:
            The run of the worker.
        """
        return self.worker.run(
            self.env_name, self.name, request, items, source=self.source(), secrets=self.secrets
        )

    def introspect(self) -> dict[str, Any]:
        """Returns the versions of the environment of the worker, for the manifest."""
        return self.worker.introspect(self.env_name, self.name, self.source())


class PromptEmbedder(MethodAdapter):
    """Methods that embed the watermark during the generation (logits or prompt).

    Attributes:
        one_sample_per_item: Whether the method generates one sample at a time (for example
            MCGMark, which does not support several sequences at once): one item per sample,
            with its own seed (D9: pairing with the baseline per problem). The others: one item
            per problem with n samples and the seed of the baseline.
        twin_baseline: Whether the method has a twin baseline (for example MCGMark with the
            prefill of the fence): same worker, same prompt, same seeds, watermark off (stage
            ``generate_baseline_twin``).
    """

    one_sample_per_item: ClassVar[bool] = False
    twin_baseline: ClassVar[bool] = False

    def seed_scheme(self) -> str:
        """Returns the seed scheme recorded in the manifest: ``per_problem`` or ``per_sample``."""
        return "per_sample" if self.one_sample_per_item else "per_problem"

    def sample_seed(self, model: ModelSpec, problem: Problem, index: int) -> int:
        """Derives the seed of the sample ``index`` (scheme ``per_sample``)."""
        return derive_seed(
            self.cfg.global_seed,
            "gen",
            model.model_id,
            problem.problem_key,
            str(problem.language),
            index,
        )

    def expected_message(self, model: ModelSpec, problem: Problem, index: int) -> str | None:
        """Returns the expected message of a sample (multi-bit methods only; ``None`` here)."""
        return None

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Returns the values of ``EMBED_COLUMNS`` from a worker result (``None`` if not measured).

        Args:
            result: Result of the worker for one sample, or ``None`` if it is missing.

        Returns:
            Column → value.
        """
        extra = result.extra if result is not None else {}
        return {name: extra.get(name) for name in EMBED_COLUMNS}

    def request_hparams(self, problems: Sequence[Problem]) -> dict[str, Any]:
        """Returns extra native parameters that depend on the problems, not on the configuration.

        For example on the level. They enter the request to the worker and the manifest, **not**
        the ``config_hash``, so the same configuration has the same hash on all the levels.

        Args:
            problems: Problems sent to the worker in the request.

        Returns:
            The extra parameters; none here.
        """
        return {}

    def embed_from_prompts(
        self,
        problems: Sequence[Problem],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        n: int,
        prompts: PromptBuilder,
        run_dir: Path,
        device: str = "cuda:0",
        extractor: CodeExtractor | None = None,
        watermark: bool = True,
        decoding_by_dataset: dict[str, dict[str, Any]] | None = None,
    ) -> EmbedRun:
        """Generates N marked samples per problem, with the extracted code (single rule D4).

        The problems of unsupported languages give N ``NOT_APPLICABLE`` rows without the worker.
        With ``watermark=False`` (only methods with ``twin_baseline``) the worker generates the
        twin baseline: the same pipeline of the method with the watermark off
        (``hparams.watermark``), ``llm_baseline`` samples with ``method`` set.

        Args:
            problems: Problems of the cell, in order.
            hp: Configuration of the method with the protocol names.
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            decoding: Decoding parameters of the cell (temperature, ``top_p``, tokens).
            n: Number of samples to generate for each problem.
            prompts: Builder of the chat messages of each problem.
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Torch device of the worker (for example ``cuda:0`` or ``cpu``).
            extractor: Code extractor; ``FencedCodeExtractor`` by default.
            watermark: ``False`` for the twin baseline.
            decoding_by_dataset: Decoding of the datasets that do not use the one of the cell
                (D40: ClassEval with 2,048 tokens): their problems go to the worker in a separate
                call, with its own folder ``run_dir/decoding_<dataset>`` (for resuming), and the
                results are merged.

        Returns:
            The marked samples with the diagnostics.

        Raises:
            ConfigError: If ``watermark`` is false and the method has no twin baseline.
        """
        if not watermark and not self.twin_baseline:
            raise ConfigError(f"{self.name} has no twin baseline")
        extractor = extractor or FencedCodeExtractor()
        native = self.to_native_hparams(hp)
        if not watermark:
            native = {**native, "watermark": False}
        seed_of = self._seed_function(problems, model)
        supported = [p for p in problems if self.supports(p.language)]
        native = {**native, **self.request_hparams(supported)}
        results: dict[tuple[str, int], WorkerResult] = {}
        worker_run: WorkerRun | None = None
        request_dict: dict[str, Any] | None = None
        overrides = decoding_by_dataset or {}
        groups: dict[str | None, list[Problem]] = {}
        for p in supported:
            groups.setdefault(p.dataset if p.dataset in overrides else None, []).append(p)
        runs: list[WorkerRun] = []
        for dataset, group in sorted(groups.items(), key=lambda kv: kv[0] or ""):
            item_decoding = dict(decoding if dataset is None else overrides[dataset])
            if self.one_sample_per_item:
                item_decoding["num_return_sequences"] = 1
            group_dir = run_dir if dataset is None else run_dir / f"decoding_{dataset}"
            group_dir.mkdir(parents=True, exist_ok=True)
            request = self.build_request(
                WorkerOp.EMBED,
                model,
                hp,
                key_id,
                item_decoding,
                prompts.system_prompt,
                group_dir,
                device,
            )
            if native != request.hparams:
                request = dataclasses.replace(request, hparams=native)
            if request_dict is None or dataset is None:
                request_dict = request.to_dict()
            items = self._embed_items(group, model, prompts, n, seed_of)
            runs.append(self.run_worker(request, items))
        if runs:
            worker_run = merge_runs(runs)
            results = self._index_results(worker_run)
            if overrides and request_dict is not None:
                request_dict = {**request_dict, "decoding_by_dataset": dict(overrides)}
        samples, metrics = self.samples_from_results(
            problems, results, hp, model, key_id, n, extractor, watermark
        )
        return EmbedRun(
            samples=samples,
            worker=worker_run,
            native_hparams=native,
            request=request_dict,
            metrics=metrics,
        )

    def rewrite_items(
        self,
        items: Sequence[WorkerItem],
        problems: Sequence[Problem],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        system_prompt: str,
        run_dir: Path,
        device: str = "cuda:0",
    ) -> WorkerRun:
        """Generates marked code from given messages (T3.1, ADR-014 §3).

        One sample per item (``n = 1``), with the key ``key_id`` and the configuration ``hp``;
        the parameters of the level (:meth:`request_hparams`) come from ``problems``.

        Args:
            items: Items with the samples to rewrite and their expected messages.
            problems: Problems of the items; they give the parameters of the level.
            hp: Configuration of the method with the protocol names.
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            decoding: Decoding parameters passed to the worker (temperature, ``top_p``, tokens).
            system_prompt: Text of the system prompt given to the generator.
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Torch device of the worker (for example ``cuda:0`` or ``cpu``).

        Returns:
            The raw run of the worker.
        """
        native = {**self.to_native_hparams(hp), **self.request_hparams(problems)}
        request = self.build_request(
            WorkerOp.EMBED,
            model,
            hp,
            key_id,
            {**decoding, "num_return_sequences": 1},
            system_prompt,
            run_dir,
            device,
        )
        if native != request.hparams:
            request = dataclasses.replace(request, hparams=native)
        return self.run_worker(request, list(items))

    def _seed_function(self, problems: Sequence[Problem], model: ModelSpec) -> Any:
        """Returns the function that gives the seed of a sample.

        The seed is the one of the sample (one sample per item) or the one of the problem.

        Args:
            problems: Problems of the cell, in order.
            model: Specification of the generator model (paths, snapshot, ``model_id``).

        Returns:
            A function ``(problem, index) -> seed``.
        """
        problem_seeds = {
            p.problem_key: generation_seed(
                self.cfg.global_seed, model.model_id, p.problem_key, p.language
            )
            for p in problems
        }

        def seed_of(problem: Problem, index: int) -> int:
            """Returns the seed of the sample ``index`` of ``problem``."""
            if self.one_sample_per_item:
                return self.sample_seed(model, problem, index)
            return problem_seeds[problem.problem_key]

        return seed_of

    def samples_from_results(
        self,
        problems: Sequence[Problem],
        results: dict[tuple[str, int], WorkerResult],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        n: int,
        extractor: CodeExtractor | None = None,
        watermark: bool = True,
    ) -> tuple[list[CodeSample], list[dict[str, Any]]]:
        """Builds samples and embedding measures from the worker results.

        A problem without results (unsupported language) gives N ``NOT_APPLICABLE`` rows.

        Args:
            problems: Problems of the cell, in order.
            results: Worker results by ``(problem, index)``.
            hp: Configuration of the method with the protocol names.
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            n: Number of samples to generate for each problem.
            extractor: Code extractor; ``FencedCodeExtractor`` by default.
            watermark: ``False`` for the twin baseline.

        Returns:
            The samples and their measures, in the same order.
        """
        extractor = extractor or FencedCodeExtractor()
        cfg_hash = self.config_hash(hp)
        seed_of = self._seed_function(problems, model)
        samples = []
        metrics = []
        for problem in problems:
            for index in range(n):
                found = results.get((problem.problem_key, index))
                metrics.append(self.embed_metrics(found))
                if found is None:
                    status, raw = EmbedStatus.NOT_APPLICABLE, None
                else:
                    status, raw = found.status, found.raw_output
                if raw is not None and status in (EmbedStatus.OK, EmbedStatus.PARTIAL):
                    code, ok = extractor.extract(raw, problem)
                else:
                    code, ok = "", False
                samples.append(
                    self._sample(
                        problem,
                        model,
                        cfg_hash,
                        key_id,
                        index,
                        seed_of(problem, index),
                        raw,
                        code,
                        ok,
                        status,
                        self.expected_message(model, problem, index),
                        watermark,
                    )
                )
        return samples, metrics

    def _index_results(self, worker_run: WorkerRun) -> dict[tuple[str, int], WorkerResult]:
        """Indexes the results of the worker by ``(problem_key, sample_index)``."""
        results: dict[tuple[str, int], WorkerResult] = {}
        for worker_result in worker_run.results:
            if self.one_sample_per_item:
                problem_key, _, index_text = worker_result.item_id.rpartition("#")
                results[(problem_key, int(index_text))] = worker_result
            else:
                key = (worker_result.item_id, int(worker_result.sample_index or 0))
                results[key] = worker_result
        return results

    def _embed_items(
        self,
        problems: Sequence[Problem],
        model: ModelSpec,
        prompts: PromptBuilder,
        n: int,
        seed_of: Any,
    ) -> list[WorkerItem]:
        """Builds the items of the worker: one per problem (n samples) or one per sample.

        Args:
            problems: Problems of the cell, in order.
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            prompts: Builder of the chat messages of each problem.
            n: Number of samples to generate for each problem.
            seed_of: Function ``(problem, index) -> seed``.

        Returns:
            The items.
        """
        items: list[WorkerItem] = []
        for p in problems:
            messages = prompts.build(p)
            if self.one_sample_per_item:
                items += [
                    WorkerItem(
                        item_id=f"{p.problem_key}#{i}",
                        language=str(p.language),
                        seed=seed_of(p, i),
                        prompt_messages=messages,
                        code=None,
                        context_prompt=None,
                        expected_message=self.expected_message(model, p, i),
                        n=1,
                    )
                    for i in range(n)
                ]
            else:
                items.append(
                    WorkerItem(
                        item_id=p.problem_key,
                        language=str(p.language),
                        seed=seed_of(p, 0),
                        prompt_messages=messages,
                        code=None,
                        context_prompt=None,
                        expected_message=None,
                        n=n,
                    )
                )
        return items

    def _sample(
        self,
        problem: Problem,
        model: ModelSpec,
        cfg_hash: str,
        key_id: str,
        index: int,
        seed: int,
        raw: str | None,
        code: str,
        ok: bool,
        status: str,
        expected_message: str | None = None,
        watermark: bool = True,
    ) -> CodeSample:
        """Builds a generated sample.

        The twin baseline has the baseline source, method and configuration to tell it apart
        from the normal baseline, and no key.

        Args:
            problem: Problem of the sample (key, dataset, level, split).
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            cfg_hash: ``config_hash`` of the configuration that generated the sample.
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            index: Index of the sample within its problem.
            seed: Seed used to generate the sample, recorded in ``CodeSample.seed``.
            raw: Raw output of the generator, if any.
            code: Code extracted from ``raw`` with rule D4 (empty if it failed).
            ok: Whether the extraction succeeded.
            status: Embedding status returned by the worker.
            expected_message: Expected message of the multi-bit methods, if any.
            watermark: ``False`` for the twin baseline.

        Returns:
            The sample.
        """
        source = Source.LLM_WATERMARKED if watermark else Source.LLM_BASELINE
        key = key_id if watermark else None
        embed_status = status if watermark or status != EmbedStatus.OK else None
        return CodeSample(
            sample_id=sample_id(
                source=source,
                problem_key=problem.problem_key,
                language=problem.language,
                model_id=model.model_id,
                method=self.name,
                config_hash=cfg_hash,
                key_id=key,
                sample_index=index,
            ),
            problem_key=problem.problem_key,
            dataset=problem.dataset,
            language=problem.language,
            level=problem.level,
            split=problem.split,
            source=source,
            model_id=model.model_id,
            method=self.name,
            config_hash=cfg_hash,
            key_id=key,
            sample_index=index,
            seed=seed,
            raw_output=raw,
            code=code,
            extraction_ok=ok,
            embed_status=embed_status,
            expected_message=expected_message,
            parent_id=None,
            attack_id=None,
            attack_params_hash=None,
            attack_status=None,
            contamination_risk=problem.contamination_risk,
        )


@dataclass(frozen=True)
class DetectInput:
    """Code to evaluate: identity, language and conditioning context (SPEC §9.1).

    Attributes:
        item_id: Identifier of the item, returned in the result (usually the sample id).
        language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).
        code: Source code to evaluate.
        prompt_messages: Messages of the prompt, if the detection uses them.
        context_prompt: Conditioning context for the detection, if any (SWEET, STONE).
        expected_message: Expected message of the multi-bit methods, if any.
    """

    item_id: str
    language: str
    code: str
    prompt_messages: list[dict[str, str]] | None = None
    context_prompt: str | None = None
    expected_message: str | None = None


class CodeEmbedder(MethodAdapter):
    """Post-hoc methods that mark existing code (SPEC §7.2; ACW).

    The input is the baseline samples (SPEC §9.2): one item per sample, with the extracted code;
    the output is one ``llm_watermarked`` sample per baseline sample, with ``parent_id`` equal to
    the starting sample.
    """

    def embed_from_code(
        self,
        samples: Sequence[CodeSample],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        run_dir: Path,
        device: str = "cpu",
    ) -> EmbedRun:
        """Marks the code of baseline samples, one marked sample per baseline sample.

        Unsupported languages give ``NOT_APPLICABLE`` without the worker. When the embedding
        fails (for example ACW with no applicable rule) the output code is the starting code,
        which counts for Pass@1 (I2 for the TPR).

        Args:
            samples: Baseline samples whose code is marked.
            hp: Configuration of the method with the protocol names.
            model: Generator model of the samples.
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Torch device of the worker (for example ``cuda:0`` or ``cpu``).

        Returns:
            The marked samples with the diagnostics.
        """
        native = self.to_native_hparams(hp)
        cfg_hash = self.config_hash(hp)
        supported = [s for s in samples if self.supports(s.language)]
        results: dict[str, WorkerResult] = {}
        worker_run: WorkerRun | None = None
        request_dict: dict[str, Any] | None = None
        if supported:
            request = self.build_request(WorkerOp.EMBED, model, hp, key_id, {}, "", run_dir, device)
            request_dict = request.to_dict()
            items = [
                WorkerItem(
                    item_id=s.sample_id,
                    language=str(s.language),
                    seed=int(s.seed or 0),
                    prompt_messages=None,
                    code=s.code,
                    context_prompt=None,
                    expected_message=None,
                    n=1,
                )
                for s in supported
            ]
            worker_run = self.run_worker(request, items)
            results = {r.item_id: r for r in worker_run.results}
        out: list[CodeSample] = []
        metrics: list[dict[str, Any]] = []
        for parent in samples:
            found = results.get(parent.sample_id)
            status = EmbedStatus.NOT_APPLICABLE if found is None else found.status
            if found is None:
                code = ""
            elif status == EmbedStatus.OK:
                code = found.code or ""
            else:
                code = parent.code
            metrics.append(self.embed_metrics(found))
            out.append(
                CodeSample(
                    sample_id=sample_id(
                        source=Source.LLM_WATERMARKED,
                        problem_key=parent.problem_key,
                        language=parent.language,
                        model_id=parent.model_id,
                        method=self.name,
                        config_hash=cfg_hash,
                        key_id=key_id,
                        sample_index=parent.sample_index,
                        parent_id=parent.sample_id,
                    ),
                    problem_key=parent.problem_key,
                    dataset=parent.dataset,
                    language=parent.language,
                    level=parent.level,
                    split=parent.split,
                    source=Source.LLM_WATERMARKED,
                    model_id=parent.model_id,
                    method=self.name,
                    config_hash=cfg_hash,
                    key_id=key_id,
                    sample_index=parent.sample_index,
                    seed=parent.seed,
                    raw_output=None,
                    code=code,
                    extraction_ok=parent.extraction_ok,
                    embed_status=status,
                    expected_message=None,
                    parent_id=parent.sample_id,
                    attack_id=None,
                    attack_params_hash=None,
                    attack_status=None,
                    contamination_risk=parent.contamination_risk,
                )
            )
        return EmbedRun(
            samples=out,
            worker=worker_run,
            native_hparams=native,
            request=request_dict,
            metrics=metrics,
        )

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Returns the values of ``EMBED_COLUMNS`` from a worker result (``None`` if not measured).

        Args:
            result: Result of the worker for one sample, or ``None`` if it is missing.

        Returns:
            Column → value.
        """
        extra = result.extra if result is not None else {}
        return {name: extra.get(name) for name in EMBED_COLUMNS}

    def seed_scheme(self) -> str:
        """Returns ``baseline``: no generation, the seed is the one of the baseline sample."""
        return "baseline"


class Detector(MethodAdapter):
    """Methods with detection (all of them): one score per code, higher = more marked.

    Attributes:
        secondary_scores: Secondary scores (variants of the paper, discrepancy rule in
            ``docs/decisions/method-integration-rules.md``): name → key of
            ``DetectionRecord.extra``. Each has its own threshold (stage ``calibrate``) and its
            own metrics ``tpr_at_fpr_<name>`` and ``auroc_<name>`` (stage ``metrics``).
        primary_score: Main score taken from ``DetectionRecord.extra`` instead of the native
            score of the code (second case of the discrepancy rule, for example STONE, D16). The
            native score stays available as a secondary score named ``native_score_name``.
            ``None`` means native.
        native_score_name: Name of the native score when it is secondary.
        message_bits: Length of the message of the multi-bit methods (ADR-017 §2): MCGMark 12
            (D1), ``mcss`` and ``multimark`` 24; ``None`` for the methods without a message.
    """

    secondary_scores: ClassVar[dict[str, str]] = {}
    primary_score: ClassVar[str | None] = None
    native_score_name: ClassVar[str] = "native"
    message_bits: ClassVar[int | None] = None

    def secondary_score(self, name: str, extra: dict[str, Any]) -> float | None:
        """Returns a secondary score from the ``extra`` of a detection (higher = more marked).

        Args:
            name: Name of the secondary score (a key of ``secondary_scores``).
            extra: ``extra`` of the detection, with the values of the secondary scores.

        Returns:
            The score, or ``None`` if missing.
        """
        value = extra.get(self.secondary_scores[name])
        return None if value is None else float(value)

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Returns the expected message of any code (also a negative) from its identifiers.

        ``None`` for the methods without a message (MCGMark overrides it, SPEC §9.5).

        Args:
            model: Specification of the generator model (paths, snapshot, ``model_id``).
            problem_key: Key of the problem of the code.
            language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).
            index: Index of the sample within its problem, or ``None`` for a negative.

        Returns:
            The message, or ``None``.
        """
        return None

    def bits_correct(self, result: WorkerResult) -> int | None:
        """Returns the bits of the message decoded correctly (column ``bits_correct``, ADR-017 §1).

        Default (the earlier behaviour, MCGMark, D1): ``None`` if the decoded message or the
        score is missing, otherwise the score, which is the number of bits equal to the expected
        message. The methods whose score does not count bits (``mcss``, ``multimark``) override
        it by reading ``extra["bits_correct"]``.

        Args:
            result: Result of the worker (stage ``detect``).

        Returns:
            The number of correct bits, or ``None``.
        """
        if result.decoded_message is None or result.score is None:
            return None
        return int(result.score)

    def detect_codes(
        self,
        inputs: Sequence[DetectInput],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        run_dir: Path,
        device: str = "cuda:0",
    ) -> list[WorkerResult]:
        """Detects the watermark in the given codes.

        The unsupported languages give ``NOT_APPLICABLE`` without calling the worker.

        Args:
            inputs: Codes to evaluate, with their identifiers and contexts.
            hp: Configuration of the method with the protocol names.
            model: Specification of the model loaded by the worker (paths, snapshot).
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).
            decoding: Decoding parameters passed to the worker (temperature, ``top_p``, tokens).
            run_dir: Work folder of the worker (items, results and log, for resuming).
            device: Torch device of the worker (for example ``cuda:0`` or ``cpu``).

        Returns:
            One ``WorkerResult`` per input, in the given order (I1).
        """
        supported = [x for x in inputs if self.supports(x.language)]
        found: dict[str, WorkerResult] = {}
        if supported:
            request = self.build_request(
                WorkerOp.DETECT, model, hp, key_id, decoding, "", run_dir, device
            )
            items = [
                WorkerItem(
                    item_id=x.item_id,
                    language=str(x.language),
                    seed=0,
                    prompt_messages=x.prompt_messages,
                    code=x.code,
                    context_prompt=x.context_prompt,
                    expected_message=x.expected_message,
                    n=1,
                )
                for x in supported
            ]
            for result in self.run_worker(request, items).results:
                found[result.item_id] = result
        return [
            found.get(x.item_id)
            or WorkerResult(
                item_id=x.item_id,
                sample_index=None,
                status=DetectStatus.NOT_APPLICABLE,
                raw_output=None,
                code=None,
                score=None,
                native_decision=None,
                decoded_message=None,
            )
            for x in inputs
        ]
