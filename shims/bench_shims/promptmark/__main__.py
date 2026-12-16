"""Shim of PromptMark (SPEC §9.4; audit ``docs/audit/promptmark.md``). Compatible with Python 3.9.

It runs in the ``promptmark`` environment with ``PYTHONPATH`` = ``shims/`` +
``build/patched/promptmark/src`` (patch 0001 in-process provider, 0002 threshold and size of the
green list as parameters). The variant is expI (``src/watermarking/exp_iterative_wm.py``,
iterative loop with a frequency-based green list).

Configuration of the method (the configuration points of the code, audit §3): ``SEED_KEY`` =
key of the framework, ``Z_THRESHOLD``, ``G_MIN``/``G_MAX`` and ``max_iterations`` from the
hyperparameters; the frequency list (D8) is written in ``<work>/results/dataset/`` and the
working folder is the current directory, because the code reads ``base_dir="."``.

- **embed** (one sample per item): record with ``prompt`` = user message of the framework and
  ``test_list`` = examples of the prompt (``examples.prompt_examples``, audit §8), empty if
  ``correctness_loop`` is false (L2, D27); ``run_phase1`` with the ``inprocess_hf`` provider
  (seed of the sample at the first generation, then ``derive_seed(seed, "promptmark-iter",
  t)``). ``raw_output`` = full response of the chosen candidate (rule D4 applies to that text);
  ``extra`` holds all the iterations and the counts.
- **detect**: ``detect_watermark("", code, ...)`` like ``evaluate_candidate``; score
  ``generated_score`` = −log10 p; variant of the paper (adaptive p) as a secondary measure.

Execution of the examples (audit §9): child process of the repository (2 s timeout unchanged),
with limits applied by replacing ``shared_utils.run_code_with_tests`` with a wrapper that, in
the child, uses a dedicated temporary folder under ``$WMB_TMP``, cleans the environment, hides
the GPU and sets ``setrlimit`` on memory, files, processes and CPU before running the code.

Attributes:
    KEEP_ENV: Environment variables kept in the child process.
    EXACT_BELOW: Below this number of tokens the paper uses the exact binomial (Eq. 5).
    CHILD_ENV: Environment variables set in the child process (no GPU, one thread).
    MEMORY_EXTRA: Address space allowed beyond the one inherited from the worker (2 GB).
    FILE_SIZE: Maximum size of a file written by the child (64 MB).
    CPU_SECONDS: CPU time limit of the child, above the 2 s timeout of the repository.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult, derive_seed
from bench_contracts.enums import DetectStatus, EmbedStatus

from bench_shims._common.base import ShimBase
from bench_shims._common.decoding import (
    build_generation_config,
    effective_config,
    torch_dtype,
)
from bench_shims._common.runner import main
from bench_shims.promptmark.examples import prompt_examples
from bench_shims.promptmark.sites import free_identifiers

KEEP_ENV = ("PATH", "LANG", "LC_ALL", "LC_CTYPE")
EXACT_BELOW = 30
CHILD_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
MEMORY_EXTRA = 2 * 1024**3
FILE_SIZE = 64 * 1024**2
CPU_SECONDS = 10


def _virtual_memory() -> int:
    """Returns the virtual memory of the process, from ``/proc/self/statm``.

    Returns:
        The size of the address space, in bytes.
    """
    with open("/proc/self/statm") as handle:
        pages = int(handle.read().split()[0])
    return pages * os.sysconf("SC_PAGE_SIZE")


def apply_limits() -> None:
    """Sets the limits of the child process that runs the generated code (audit §9).

    Address space (current size plus ``MEMORY_EXTRA``), file size, no new process or thread,
    and CPU time.
    """
    import resource

    limit = _virtual_memory() + MEMORY_EXTRA
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE, FILE_SIZE))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))


def limited(original: Callable[..., Any], tmp_root: str) -> Callable[..., Any]:
    """Wraps ``run_code_with_tests`` so that it runs with the limits in the child process.

    Args:
        original: Original ``run_code_with_tests`` of the repository.
        tmp_root: Folder under which the temporary working folders are created.

    Returns:
        The wrapper, with the same signature as the original.
    """

    def run(code: str, test_imports: Any, tests: Any, return_dict: Any) -> Any:
        """Runs the original in a fresh folder, with a clean environment and the limits."""
        workdir = tempfile.mkdtemp(prefix="exec_", dir=tmp_root)
        try:
            os.chdir(workdir)
            for key in list(os.environ):
                if key not in KEEP_ENV:
                    del os.environ[key]
            os.environ.update(CHILD_ENV)
            os.environ["HOME"] = workdir
            os.environ["TMPDIR"] = workdir
            apply_limits()
            return original(code, test_imports, tests, return_dict)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return run


def adaptive_p(green: int, total: int, gamma: float) -> Optional[float]:
    """Computes the adaptive p-value of the paper (Eq. 5).

    Exact binomial when the number of tokens is below ``EXACT_BELOW``, normal approximation
    otherwise.

    Args:
        green: Number of green tokens.
        total: Number of tokens.
        gamma: Expected fraction of green tokens.

    Returns:
        The p-value, or ``None`` when there are no tokens or ``gamma`` is not in (0, 1).
    """
    if total == 0 or not 0 < gamma < 1:
        return None
    from scipy.stats import binom, norm

    if total < EXACT_BELOW:
        return float(binom.sf(green - 1, total, gamma))
    z = (green - total * gamma) / math.sqrt(total * gamma * (1 - gamma))
    return float(norm.sf(z))


class PromptMarkShim(ShimBase):
    """Embedding (iterative loop) and detection with the implementation of PromptMark.

    Attributes:
        method: Name of the method (``promptmark``).
        request: Request of the worker.
        hp: Hyperparameters of the request.
        workdir: Working folder of the repository code (``promptmark_work`` next to the
            output file).
        tmp_root: Temporary folder of the example executions.
        su: Module ``shared_utils`` of the repository.
        lp: Module ``llm_providers`` of the repository.
        exp: Module ``exp_iterative_wm`` of the repository.
        iter_cap: Maximum number of iterations.
        model: Generator, loaded only for embed (``None`` for detect).
        generation_config: Generation configuration (embed only).
        tokenizer: Tokenizer of the generator (embed only).
    """

    method = "promptmark"

    def setup(self, request: WorkerRequest) -> None:
        """Prepares the working folder, imports and configures the repository code.

        It writes the frequency lists, moves into the working folder (the code reads the lists
        from ``base_dir="."``), sets the key, threshold and green-list bounds, wraps the example
        execution with the limits and, for embed, loads the model.

        Args:
            request: Request of the worker.
        """
        self.request = request
        self.hp = dict(request.hparams)
        run_dir = os.path.dirname(os.path.abspath(request.output_path))
        self.workdir = os.path.join(run_dir, "promptmark_work")
        self._write_frequencies(self.workdir)
        os.chdir(self.workdir)
        tmp = os.environ.get("WMB_TMP") or tempfile.gettempdir()
        os.makedirs(tmp, exist_ok=True)
        self.tmp_root = tempfile.mkdtemp(prefix="promptmark_", dir=tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            import llm_providers
            import shared_utils

            sys.path.insert(0, os.path.join(os.path.dirname(shared_utils.__file__), "watermarking"))
            import exp_iterative_wm as exp
        self.su, self.lp, self.exp = shared_utils, llm_providers, exp
        exp.SEED_KEY = str(request.key)
        exp.Z_THRESHOLD = float(self.hp["z_threshold"])
        exp.G_MIN = int(self.hp["g_min"])
        exp.G_MAX = int(self.hp["g_max"])
        self.iter_cap = int(self.hp["iter_cap"])
        shared_utils.run_code_with_tests = limited(shared_utils.run_code_with_tests, self.tmp_root)
        self.model = None
        self.generation_config = None
        self._seeds: List[int] = []
        self._used_seeds: List[int] = []
        if request.op == "embed":
            self._load_model(request)
        self._logged_config = False

    def _write_frequencies(self, workdir: str) -> None:
        """Writes the frequency list of the framework (D8) in the files read by the code.

        The code adds up two lists: the second one (``mbpp_letter_freqs.json``) stays empty.

        Args:
            workdir: Working folder.
        """
        target = os.path.join(workdir, "results", "dataset")
        os.makedirs(target, exist_ok=True)
        lists = {
            "humaneval_letter_freqs.json": {
                "letter_freqs": self.hp["letter_freqs"],
                "total_identifiers": self.hp["total_identifiers"],
            },
            "mbpp_letter_freqs.json": {"letter_freqs": {}, "total_identifiers": 0},
        }
        for name, data in lists.items():
            with open(os.path.join(target, name), "w", encoding="utf-8") as handle:
                json.dump(data, handle)

    def _load_model(self, request: WorkerRequest) -> None:
        """Loads the model and installs the in-process provider in the repository code.

        Args:
            request: Request of the worker.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            request.tokenizer_path, local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            request.model_path, torch_dtype=torch_dtype(request.decoding), local_files_only=True
        ).to(request.device)
        self.model.eval()
        self.generation_config = build_generation_config(
            request.decoding, self.tokenizer, self.model
        )
        provider = self.lp.LLMProviderFactory.create(
            "inprocess_hf",
            model=self.model,
            tokenizer=self.tokenizer,
            generation_config=self.generation_config,
            system_prompt=request.system_prompt,
            device=request.device,
            seed_fn=self._next_seed,
        )
        self.su._llm_provider = provider
        self.su._current_provider_name = "inprocess_hf"

    def _next_seed(self) -> int:
        """Returns the seed of the next generation and records it as used.

        Returns:
            The seed.
        """
        seed = self._seeds.pop(0)
        self._used_seeds.append(seed)
        return seed

    def green_red_gamma(self) -> Any:
        """Computes the green and red sets and γ, as the repository code does.

        Returns:
            The green letters, the red letters, the size of the green list and γ.
        """
        exp = self.exp
        green, red, size = exp.get_red_green_sets(
            secret_key=exp.SEED_KEY, base_dir=".", g_min=exp.G_MIN, g_max=exp.G_MAX
        )
        freqs, total = exp.load_frequency_data(green, ".")
        return green, red, size, exp.calculate_gamma(freqs, total, green)

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Runs the iterative loop of PromptMark for one prompt.

        With the correctness loop off (L2, D27) ``test_list`` is empty: the method still runs
        the program, without tests, so there are 0 failed tests, correctness is always true and
        the loop iterates only on the strength of the watermark. The eligible sites (identifiers
        chosen freely by the model, audit §10) are counted for the selected code and for every
        iteration: the candidates rebuilt from the trajectory (ADR-009) choose an iteration
        other than the one of this run.

        Args:
            item: Item with the prompt and the seed.

        Returns:
            One result: ``OK`` with the full response of the chosen candidate, or ``FAILED``
            when there is no candidate.

        Raises:
            ValueError: If ``n`` is not 1.
        """
        if item.n != 1:
            raise ValueError("PromptMark generates one sample per item (n must be 1)")
        messages = item.prompt_messages or []
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        loop = bool(self.hp.get("correctness_loop", True))
        examples = prompt_examples(user) if loop else []
        record = {
            "task_id": item.item_id,
            "prompt": user,
            "test_list": examples,
            "test_imports": [],
            "canonical_solution": "",
        }
        self._seeds = [item.seed] + [
            derive_seed(item.seed, "promptmark-iter", t) for t in range(1, self.iter_cap)
        ]
        self._used_seeds = []
        evaluations: List[Dict[str, Any]] = []
        original_evaluate = self.exp.evaluate_candidate

        def recorded(record_: Any, code: str) -> Dict[str, Any]:
            """Calls ``evaluate_candidate`` and keeps its result (``run_phase1`` adds to it)."""
            result: Dict[str, Any] = original_evaluate(record_, code)
            evaluations.append(result)
            return result

        self.exp.evaluate_candidate = recorded
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                selected, _ = self.exp.run_phase1(record, max_iterations=self.iter_cap)
        finally:
            self.exp.evaluate_candidate = original_evaluate
            self._clean_tmp()
        if not selected:
            return [self.result(item, EmbedStatus.FAILED, sample_index=0, error="no candidate")]
        iterations = [self._iteration(e) for e in evaluations]
        for it in iterations:
            it["n_free_identifiers"] = free_identifiers(it["code"], user, self.su.CodeNavigator)
        retries_wm = retries_corr = 0
        for it in iterations[:-1]:
            if not it["correctness"]:
                retries_corr += 1
            elif not it["meets_z"]:
                retries_wm += 1
        green, red, size, gamma = self.green_red_gamma()
        extra: Dict[str, Any] = {
            "seed_scheme": "per_sample",
            "n_iterations": len(iterations),
            "n_retries_watermark": retries_wm,
            "n_retries_correctness": retries_corr,
            "correctness_loop": loop,
            "n_example_tests": len(examples),
            "example_tests": examples,
            "selected_iteration": selected.get("iteration"),
            "selected_code": selected.get("code", ""),
            "watermarked": bool(selected.get("meets_z")),
            "n_free_identifiers": free_identifiers(
                selected.get("code", ""), user, self.su.CodeNavigator
            ),
            "seeds": list(self._used_seeds),
            "iterations": iterations,
            "green_letters": sorted(green),
            "green_size": size,
            "gamma": gamma,
        }
        if not self._logged_config:
            extra["generation_config"] = effective_config(self.generation_config)
            self._logged_config = True
        return [
            self.result(
                item,
                EmbedStatus.OK,
                sample_index=0,
                raw_output=selected.get("full_llm_response", ""),
                extra=extra,
            )
        ]

    @staticmethod
    def _iteration(e: Dict[str, Any]) -> Dict[str, Any]:
        """Summarizes one evaluation of the loop for ``extra``.

        Args:
            e: Evaluation of a candidate, as filled by the repository code.

        Returns:
            Iteration, correctness, test counts, threshold reached, exact p, token and green
            counts, code, response and error.
        """
        return {
            "iteration": e.get("iteration"),
            "correctness": bool(e.get("correctness")),
            "tests_passed": int(e.get("tests_passed", 0)),
            "tests_failed": int(e.get("tests_failed", 0)),
            "meets_z": bool(e.get("meets_z")),
            "p_exact": float(e.get("generated_p_exact", 1.0)),
            "token_count": int(e.get("generated_token_count", 0)),
            "green_count": int(e.get("generated_green_count", 0)),
            "code": e.get("code", ""),
            "response": e.get("full_llm_response", ""),
            "error": e.get("error_message", ""),
        }

    def _clean_tmp(self) -> None:
        """Removes the temporary folders left by executions stopped by the timeout."""
        for name in os.listdir(self.tmp_root):
            shutil.rmtree(os.path.join(self.tmp_root, name), ignore_errors=True)

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Scores a code with the detector of the repository.

        The result is ``FAILED`` on a syntax error (the error branch of the code has no
        ``"unique_starts"`` and raises ``KeyError``, audit §6) and when the code has no
        identifiers.

        Args:
            item: Item with the code.

        Returns:
            The result, with ``generated_score`` (−log10 p) as score.
        """
        green, red, size, gamma = self.green_red_gamma()
        code = item.code or ""
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = self.su.detect_watermark(
                    "",
                    code,
                    green,
                    red,
                    gamma,
                    comment_enabled=self.exp.COMMENT_ENABLED,
                    z_threshold=self.exp.Z_THRESHOLD,
                )
        except KeyError:
            return self.result(
                item, DetectStatus.FAILED, error="syntax error", extra={"gamma": gamma}
            )
        total = int(res["generated_token_count"])
        green_count = int(res["generated_green_count"])
        extra = {
            "token_count": total,
            "green_count": green_count,
            "p_exact": float(res["generated_p_exact"]),
            "z_score": float(res["generated_z_score"]),
            "gamma": gamma,
            "green_size": size,
            "p_adaptive_paper": adaptive_p(green_count, total, gamma),
        }
        if total == 0:
            return self.result(item, DetectStatus.FAILED, error="no identifiers", extra=extra)
        return self.result(
            item,
            DetectStatus.OK,
            score=float(res["generated_score"]),
            native_decision=bool(res["generated_is_watermarked"]),
            extra=extra,
        )


if __name__ == "__main__":
    raise SystemExit(main(PromptMarkShim))
