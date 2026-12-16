"""PromptMark without GPU: adapter, prompt examples used in the loop, limits of the child process.

Attributes:
    FREQS: Fake letter frequencies of the identifiers.
    HE_PROMPT: HumanEval-style prompt with two valid examples and some invalid ones.
    MBPP_PROMPT: MBPP-style prompt with one valid assertion and one broken.
"""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path
from typing import Any

import pytest

from bench.config.schema import ExperimentConfig
from bench.data.promptmark_freq import LetterFrequencies
from bench.domain.errors import ConfigError
from bench.methods.adapters.promptmark import PromptMarkAdapter
from bench.methods.base import EMBED_COLUMNS, MethodAdapter
from tests.conftest import REPO_ROOT
from tests.unit.test_adapters import _problem, echo_client

sys.path.insert(0, str(REPO_ROOT / "shims"))
from bench_shims.promptmark.examples import prompt_examples

FREQS = LetterFrequencies(
    letter_freqs={c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")},
    total_identifiers=351,
    n_programs=10,
    n_skipped=0,
    source="test",
)


@pytest.fixture(autouse=True)
def fake_commit_and_freqs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixes the source commit and the letter frequencies of PromptMark for every test.

    Args:
        monkeypatch: Pytest fixture used to replace them.
    """
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "c" * 40)
    monkeypatch.setattr(PromptMarkAdapter, "frequencies", lambda self: FREQS)


def test_promptmark_hparams(cfg: ExperimentConfig) -> None:
    """Checks the PromptMark hyperparameters, their native form, their limits and capabilities.

    Args:
        cfg: Real configuration.
    """
    a = PromptMarkAdapter(cfg.methods_catalog["promptmark"], cfg, echo_client())
    hp = a.default_hparams()
    assert hp == {"iter_cap": 5, "z_threshold": 2.12, "green_size": None}
    native = a.to_native_hparams(hp)
    assert native["g_min"] == 8 and native["g_max"] == 18 and native["iter_cap"] == 5
    assert native["letter_freqs"] == FREQS.letter_freqs and native["total_identifiers"] == 351
    fixed = a.to_native_hparams({**hp, "green_size": 12})
    assert fixed["g_min"] == fixed["g_max"] == 12
    assert a.config_hash(hp) != a.config_hash({**hp, "green_size": 12})
    with pytest.raises(ConfigError, match="green_size"):
        a.to_native_hparams({**hp, "green_size": 19})
    with pytest.raises(ConfigError, match="iter_cap"):
        a.to_native_hparams({**hp, "iter_cap": 0})
    with pytest.raises(ConfigError, match="missing"):
        a.to_native_hparams({"iter_cap": 5})
    assert a.supports("python") and not a.supports("java")
    assert not a.gpu_for_detect and a.seed_scheme() == "per_sample"
    assert a.source().pythonpath == a.source().root / "src"


def test_promptmark_embed_columns(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that each sample is a separate item and the metrics have the embed columns.

    Args:
        cfg: Real configuration.
        tmp_path: Temporary directory of the run.
    """
    from bench.domain.enums import Language
    from bench.generation.prompt_builder import PromptBuilder

    client = echo_client()
    a = PromptMarkAdapter(cfg.methods_catalog["promptmark"], cfg, client)
    run = a.embed_from_prompts(
        [_problem("humaneval/0", Language.PYTHON)],
        a.default_hparams(),
        cfg.models_catalog["qwen25_coder_7b"],
        "k1",
        {"num_return_sequences": 2},
        2,
        PromptBuilder.from_config(cfg.prompt),
        tmp_path,
        "cpu",
    )
    assert [it.n for it in client.last_items] == [1, 1]
    assert len(run.metrics) == 2 and set(run.metrics[0]) == set(EMBED_COLUMNS)


def test_correctness_loop_off_on_codenet_without_changing_the_hash(
    cfg: ExperimentConfig, tmp_path: Path
) -> None:
    """Checks that the correctness loop is off on CodeNet, with the same hash (D27).

    On CodeNet the request has ``correctness_loop`` false; on L1 it stays as before. The
    parameter of the level does not enter the native hyperparameters, so neither the hash; a
    batch mixing the two levels raises ``ConfigError``.

    Args:
        cfg: Real configuration.
        tmp_path: Temporary directory of the runs.
    """
    from bench.domain.enums import Language
    from bench.generation.prompt_builder import PromptBuilder

    client = echo_client()
    a = PromptMarkAdapter(cfg.methods_catalog["promptmark"], cfg, client)
    l1 = _problem("humaneval/0", Language.PYTHON)
    l2 = l1.model_copy(
        update={"problem_key": "codenet/p00001", "dataset": "codenet", "entry_point": None}
    )
    assert a.request_hparams([l1]) == {} and a.request_hparams([]) == {}
    assert a.request_hparams([l2]) == {"correctness_loop": False}
    with pytest.raises(ConfigError, match="mix"):
        a.request_hparams([l1, l2])

    def run(problem: Any, folder: str) -> Any:
        """Embeds one sample of a problem, in a folder of its own."""
        return a.embed_from_prompts(
            [problem],
            a.default_hparams(),
            cfg.models_catalog["qwen25_coder_7b"],
            "k1",
            {},
            1,
            PromptBuilder.from_config(cfg.prompt),
            tmp_path / folder,
            "cpu",
        )

    first = run(l1, "l1")
    assert "correctness_loop" not in first.request["hparams"]
    assert "correctness_loop" not in first.native_hparams
    second = run(l2, "l2")
    assert second.request["hparams"]["correctness_loop"] is False
    assert second.native_hparams["correctness_loop"] is False
    assert "correctness_loop" not in a.to_native_hparams(a.default_hparams())


HE_PROMPT = '''from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if two numbers are closer than threshold.
    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)
    False
    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
    True
    >>> print('not an expression');
    >>> x = 1
    >>> has_close_elements([1.0], 0.5)
    not python ->
    """
'''

MBPP_PROMPT = '''"""
Write a function to find the shared elements from the given two lists.
assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))
assert broken(
"""
'''


def test_prompt_examples_inside_the_framework_fence() -> None:
    """Checks the examples when the framework puts the code in a ``` block after the docstring."""
    rendered = "Complete the following Python code.\n\n```python\n" + HE_PROMPT + "```"
    assert prompt_examples(rendered) == prompt_examples(HE_PROMPT)
    assert len(prompt_examples(rendered)) == 2


def test_prompt_examples_with_trailing_comments() -> None:
    """Checks that a trailing comment does not make the assertion invalid (HumanEval/32)."""
    text = (
        "    >>> round(find_zero([1, 2]), 2) # f(x) = 1 + 2x\n    -0.5\n    >>> f('#')\n    '#'\n"
    )
    assert prompt_examples(text) == [
        "assert (round(find_zero([1, 2]), 2)) == (-0.5)",
        "assert (f('#')) == ('#')",
    ]


def test_prompt_examples() -> None:
    """Checks the assertions taken from the HumanEval and MBPP prompts."""
    assert prompt_examples(HE_PROMPT) == [
        "assert (has_close_elements([1.0, 2.0, 3.0], 0.5)) == (False)",
        "assert (has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)) == (True)",
    ]
    assert prompt_examples(MBPP_PROMPT) == [
        "assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"
    ]
    assert prompt_examples("no examples here") == []


def _child(return_dict: Any) -> None:
    """Runs, in a child process, a function under the limits of the PromptMark shim.

    The function records the working directory, the environment, the process limit and whether
    ``fork`` works.

    Args:
        return_dict: Shared dictionary; ``tmp`` is the directory of the run, and the results
            are written into it.
    """
    from bench_shims.promptmark.__main__ import limited

    def original(code: str, imports: Any, tests: Any, out: Any) -> Any:
        """Records the conditions in which it runs into ``out``."""
        import os
        import resource

        out["cwd"] = os.getcwd()
        out["cuda"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        out["secret"] = os.environ.get("HF_TOKEN")
        out["nproc"] = resource.getrlimit(resource.RLIMIT_NPROC)[0]
        try:
            os.fork()
            out["fork"] = "allowed"
        except OSError:
            out["fork"] = "blocked"
        return out

    limited(original, return_dict["tmp"])("", [], [], return_dict)


@pytest.mark.skipif(sys.platform != "linux", reason="setrlimit and /proc are Linux-only")
def test_limits_in_the_child_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the limits of the child process: directory, no GPU, no secrets, no fork.

    The directory of the run is removed at the end.

    Args:
        tmp_path: Temporary directory of the run.
        monkeypatch: Pytest fixture used to set a secret in the environment.
    """
    monkeypatch.setenv("HF_TOKEN", "secret")
    with multiprocessing.Manager() as manager:
        out = manager.dict({"tmp": str(tmp_path)})
        p = multiprocessing.Process(target=_child, args=(out,))
        p.start()
        p.join(30)
        result = dict(out)
    assert result["cwd"].startswith(str(tmp_path)) and result["cuda"] == ""
    assert result["secret"] is None and result["nproc"] == 0 and result["fork"] == "blocked"
    assert list(tmp_path.iterdir()) == []


def test_free_identifiers_exclude_names_given_in_the_prompt() -> None:
    """Checks that the free identifiers leave out the names given in the prompt.

    The identifiers are ``numbers``, ``limit``, ``total`` and ``item``; only ``total`` and
    ``item`` are free. Broken code gives ``None``.
    """
    from bench_shims.promptmark.sites import free_identifiers, prompt_block

    from bench.data.promptmark_freq import _Navigator

    user = (
        "Return the code in a single ```python code block.\n\n```python\n"
        'def add(numbers, limit):\n    """Sum."""\n```'
    )
    assert prompt_block(user).startswith("def add(numbers, limit):")
    code = (
        "def add(numbers, limit):\n    total = 0\n    for item in numbers:\n"
        "        total += item\n    return total\n"
    )
    assert free_identifiers(code, user, _Navigator) == 2
    assert free_identifiers("def broken(:", user, _Navigator) is None
