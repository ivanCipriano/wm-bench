"""Adapter of PromptMark (SPEC §9.4; audit ``docs/audit/promptmark.md``).

Attributes:
    PROTOCOL: Hyperparameters of the protocol.
    G_MIN: Lower limit of the size of the green list in the code (``get_red_green_sets``): the
        size is derived from the key in [8, 18] if ``green_size`` is null, otherwise fixed
        (patch 0002).
    G_MAX: Upper limit of the same size.
    CANDIDATES: Pool of the most frequent initials (``top_n`` of the code).
    NO_CORRECTNESS_LOOP: Datasets where the correctness loop is off (empty ``test_list``,
        D27). On CodeNet the examples of the text coincide with the only I/O case of Pass@1 and
        the code of the method runs only assertions on functions. Extended to all of L3
        (decision of the user of 30 October 2026): CodeSearchNet and The Stack have no runnable
        examples, the examples of ClassEval are stateful sequences and can coincide with the
        official tests.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from bench_contracts import WorkerResult, iter_jsonl
from bench_contracts.enums import EmbedStatus
from scipy.stats import norm

from bench.config.schema import ModelSpec
from bench.data.promptmark_freq import LetterFrequencies
from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.domain.models import Problem
from bench.methods.base import Detector, EmbedRun, PromptEmbedder
from bench.registry import METHODS

PROTOCOL = ("iter_cap", "z_threshold", "green_size")
G_MIN, G_MAX = 8, 18
CANDIDATES = 18
NO_CORRECTNESS_LOOP = frozenset({"codenet", "classeval", "codesearchnet", "thestack_cpp"})


def replay_selection(
    iterations: Sequence[dict[str, Any]], iter_cap: int, z_threshold: float
) -> tuple[int, int]:
    """Replays the choice of ``run_phase1`` on a trajectory (ADR-009).

    ``iterations`` is the trajectory with an unreachable threshold. Stop at the first iteration
    t < ``iter_cap`` with correct code and ``p_exact < norm.sf(z_threshold)``; otherwise the
    ``best`` candidate: the first correct iteration, if any, else the first one
    (``exp_iterative_wm.py:207-284``).

    Args:
        iterations: Iterations of the trajectory.
        iter_cap: Maximum number of iterations.
        z_threshold: Threshold of the loop.

    Returns:
        The index of the chosen candidate and the number of iterations run.
    """
    threshold = float(norm.sf(z_threshold))
    best: int | None = None
    steps = min(int(iter_cap), len(iterations))
    for t in range(steps):
        it = iterations[t]
        if it["correctness"] and float(it["p_exact"]) < threshold:
            return t, t + 1
        if best is None or (it["correctness"] and not iterations[best]["correctness"]):
            best = t
    return (best if best is not None else 0), steps


def replay_result(result: WorkerResult, iter_cap: int, z_threshold: float) -> WorkerResult:
    """Derives the worker result for (``iter_cap``, η) from the result of the trajectory.

    It recomputes the fields of the shim that depend on the choice: answer (``raw_output``),
    iterations run and retries, chosen iteration and code, outcome of the watermark, eligible
    sites, seeds and recorded iterations.

    Args:
        result: Result of the trajectory.
        iter_cap: Maximum number of iterations.
        z_threshold: Threshold of the loop.

    Returns:
        The replayed result; the input unchanged if it is not OK or has no iterations.
    """
    extra = dict(result.extra or {})
    trajectory = list(extra.get("iterations") or [])
    if result.status != EmbedStatus.OK or not trajectory:
        return result
    chosen, steps = replay_selection(trajectory, iter_cap, z_threshold)
    threshold = float(norm.sf(z_threshold))
    used = [{**it, "meets_z": float(it["p_exact"]) < threshold} for it in trajectory[:steps]]
    selected = used[chosen]
    extra.update(
        {
            "n_iterations": steps,
            "n_retries_correctness": sum(1 for it in used[:-1] if not it["correctness"]),
            "n_retries_watermark": sum(
                1 for it in used[:-1] if it["correctness"] and not it["meets_z"]
            ),
            "selected_iteration": selected.get("iteration", chosen),
            "selected_code": selected.get("code", ""),
            "watermarked": bool(selected["meets_z"]),
            "n_free_identifiers": selected.get("n_free_identifiers"),
            "seeds": list(extra.get("seeds") or [])[:steps],
            "iterations": used,
            "replay": {"iter_cap": int(iter_cap), "z_threshold": float(z_threshold)},
        }
    )
    return dataclasses.replace(result, raw_output=selected.get("response", ""), extra=extra)


@METHODS.register("promptmark")
class PromptMarkAdapter(PromptEmbedder, Detector):
    """PromptMark (expI): instructions in the prompt and feedback loop with the same model.

    Attributes:
        gpu_for_detect: ``False``: only AST and frequency list.
        secondary_scores: Adaptive p of the paper (Eq. 5), audit §6: secondary measure, as
            −log10 p.
        one_sample_per_item: ``True``: one feedback loop per sample (audit §10).
    """

    name: ClassVar[str] = "promptmark"
    family: ClassVar[MethodFamily] = MethodFamily.PROMPT
    gpu_for_embed: ClassVar[bool] = True
    gpu_for_detect: ClassVar[bool] = False
    secondary_scores: ClassVar[dict[str, str]] = {"p_adaptive_paper": "p_adaptive_paper"}
    one_sample_per_item: ClassVar[bool] = True

    _frequencies: LetterFrequencies | None = None

    def frequencies(self) -> LetterFrequencies:
        """Returns the frequency list of the framework (stage ``promptmark_freq``, D8), cached.

        Returns:
            The letter frequencies.

        Raises:
            ConfigError: If the artifact of the stage does not exist.
        """
        if self._frequencies is None:
            from bench.pipeline.stages.promptmark_freq import promptmark_freq_ref
            from bench.store.artifact_store import ArtifactStore

            store = ArtifactStore(self.cfg.paths.artifacts)
            ref = promptmark_freq_ref()
            if not store.exists(ref):
                raise ConfigError(f"{ref.path} not found: run the promptmark_freq stage")
            self._frequencies = store.read_model(ref, LetterFrequencies)
        return self._frequencies

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps iterations, threshold of the loop and size of the green list (audit §3).

        Args:
            hp: Protocol hyperparameters.

        Returns:
            The native hyperparameters, with the letter frequencies.

        Raises:
            ConfigError: If a hyperparameter is unknown or missing, if ``iter_cap`` < 1, or if
                ``green_size`` is not in [1, ``CANDIDATES``].
        """
        unknown = sorted(set(hp) - set(PROTOCOL))
        if unknown:
            raise ConfigError(f"promptmark: unknown hyperparameters {unknown}")
        missing = [k for k in PROTOCOL if k not in hp]
        if missing:
            raise ConfigError(f"promptmark: missing hyperparameters {missing}")
        iter_cap = int(hp["iter_cap"])
        if iter_cap < 1:
            raise ConfigError(f"promptmark: iter_cap must be >= 1, got {iter_cap}")
        size = hp["green_size"]
        if size is None:
            g_min, g_max = G_MIN, G_MAX
        else:
            g_min = g_max = int(size)
            if not 1 <= g_min <= CANDIDATES:
                raise ConfigError(f"promptmark: green_size must be in [1, {CANDIDATES}]")
        freqs = self.frequencies()
        return {
            "iter_cap": iter_cap,
            "z_threshold": float(hp["z_threshold"]),
            "g_min": g_min,
            "g_max": g_max,
            "letter_freqs": dict(freqs.letter_freqs),
            "total_identifiers": freqs.total_identifiers,
        }

    def request_hparams(self, problems: Sequence[Problem]) -> dict[str, Any]:
        """Turns the correctness loop off on the datasets of ``NO_CORRECTNESS_LOOP`` (D27).

        On L1 the request stays identical to that of M7 and M8 (no extra parameter).

        Args:
            problems: Problems of the request.

        Returns:
            ``{"correctness_loop": False}``, or an empty dictionary.

        Raises:
            ConfigError: If the problems mix datasets with and without the loop.
        """
        off = {p.dataset in NO_CORRECTNESS_LOOP for p in problems}
        if off == {True, False}:
            raise ConfigError("promptmark: problems mix datasets with and without correctness loop")
        return {"correctness_loop": False} if off == {True} else {}

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Returns the embed metrics; eligible sites = identifiers freely chosen by the model.

        Audit §10.

        Args:
            result: Worker result, or ``None``.

        Returns:
            The metrics, with ``n_sites`` from ``n_free_identifiers``.
        """
        metrics = super().embed_metrics(result)
        extra = result.extra if result is not None else {}
        metrics["n_sites"] = extra.get("n_free_identifiers")
        return metrics

    def embed_from_trajectory(
        self,
        problems: Sequence[Problem],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        n: int,
        trajectory_dir: Path,
    ) -> EmbedRun:
        """Rebuilds the samples of a candidate from the results of the trajectory (ADR-009).

        No generation: the results of the worker of the trajectory (``results.jsonl`` in its
        work folder) are read and, for each sample, the iteration where the loop with
        (``iter_cap``, η) would have stopped is chosen. The trajectory must have the same
        correctness loop as the candidate (D27). With repeated rows the last one wins, as in
        ``WorkerClient.collect``.

        Args:
            problems: Problems.
            hp: Protocol hyperparameters of the candidate.
            model: Generator model.
            key_id: Key.
            n: Samples per problem.
            trajectory_dir: Work folder of the trajectory.

        Returns:
            The embed run, with ``replayed_from`` set to the trajectory.

        Raises:
            ConfigError: If the results of the trajectory are missing or incomplete, or if
                their correctness loop differs from the candidate's.
        """
        path = trajectory_dir / "results.jsonl"
        if not path.is_file():
            raise ConfigError(f"{path} not found: run the trajectory first (hpo.part=trajectories)")
        rows = [WorkerResult.from_dict(row) for row in iter_jsonl(path)]
        loop = self.request_hparams(problems).get("correctness_loop", True)
        wrong = [
            r.item_id
            for r in rows
            if r.status == EmbedStatus.OK and (r.extra or {}).get("correctness_loop", True) != loop
        ]
        if wrong:
            raise ConfigError(
                f"trajectory {trajectory_dir}: correctness loop differs from the candidate's "
                f"({len(wrong)} sample(s), e.g. {wrong[0]})"
            )
        results: dict[tuple[str, int], WorkerResult] = {}
        for row in rows:
            problem_key, _, index = row.item_id.rpartition("#")
            results[(problem_key, int(index))] = replay_result(
                row, int(hp["iter_cap"]), float(hp["z_threshold"])
            )
        supported = {p.problem_key for p in problems if self.supports(p.language)}
        missing = [(k, i) for k in sorted(supported) for i in range(n) if (k, i) not in results]
        if missing:
            raise ConfigError(f"trajectory {trajectory_dir} lacks {len(missing)} sample(s)")
        samples, metrics = self.samples_from_results(problems, results, hp, model, key_id, n)
        return EmbedRun(
            samples=samples,
            worker=None,
            native_hparams={
                **self.to_native_hparams(hp),
                **self.request_hparams([p for p in problems if self.supports(p.language)]),
            },
            request=None,
            metrics=metrics,
            replayed_from=trajectory_dir.parent.name,
        )

    def secondary_score(self, name: str, extra: dict[str, Any]) -> float | None:
        """Returns −log10 of the adaptive p (like the main score); p = 0 gives +inf.

        Args:
            name: Name of the secondary score.
            extra: ``extra`` of the detection.

        Returns:
            The score, or ``None`` if p is missing.
        """
        p = extra.get(self.secondary_scores[name])
        if p is None:
            return None
        return math.inf if float(p) <= 0.0 else -math.log10(float(p))
