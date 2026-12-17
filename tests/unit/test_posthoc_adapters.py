"""Adapters and shims of ``mcss`` and ``multimark`` (``PIPELINE_metodo.md``, P2 steps 1–2).

``PIPELINE_metodo.md`` is the specification of the MultiMark library. Adapters: profiles of §3.11
equal to ``configs/method/*.yaml``, allowed values equal to those of the library, validation of the
keys, ``config_hash`` without ``registry_seed``, 24-bit message, ``bits_correct`` from ``extra``.
Shim: ``PosthocShim`` with the library of the submodule, in process, on a synthetic fragment (round
trip) and on code without sites.

Attributes:
    METHODS: The two post-hoc methods.
    PREVIOUS: Library commit 3c47a1f, used by the ``mcss`` configuration ae63f16de28f.
    EMBED_SCRIPT: Embedding run in a separate process (the two libraries have the same package
        name).
    ROUND4_LIBRARY: Library commit 0664817, of round 4.
    _D: Hyperparameters of configuration D, without neural proposer.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
from bench_contracts import WorkerItem, WorkerRequest, WorkerResult

from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.domain.ids import config_hash
from bench.methods.adapters.mcss import McssAdapter
from bench.methods.adapters.multimark import (
    CHOICES,
    NATIVE_NAMES,
    MultimarkAdapter,
    PosthocMultibitAdapter,
    flatten,
    message_bits,
)
from bench.methods.base import CodeEmbedder, Detector, MethodAdapter
from bench.pipeline.stages.watermark import make_adapter
from tests.conftest import REPO_ROOT
from tests.unit.test_inventory_scripts import LIBRARY, needs_library

METHODS = ("mcss", "multimark")


@pytest.fixture(autouse=True)
def fake_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fakes the source commit of the methods.

    Args:
        monkeypatch: Pytest fixture used to replace ``MethodAdapter.source_commit``.
    """
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "c" * 40)


def _adapter(cfg: ExperimentConfig, method: str) -> PosthocMultibitAdapter:
    """Returns the adapter of a post-hoc method, checking its class.

    Args:
        cfg: Real configuration.
        method: ``mcss`` or ``multimark``.
    """
    adapter = make_adapter(cfg, method)
    assert isinstance(adapter, PosthocMultibitAdapter)
    return adapter




@pytest.mark.parametrize("method", METHODS)
def test_capabilities(cfg: ExperimentConfig, method: str) -> None:
    """Checks capabilities, devices, secondary scores, languages, environment and copy.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: ``mcss`` or ``multimark``.
    """
    a = _adapter(cfg, method)
    assert isinstance(a, CodeEmbedder) and isinstance(a, Detector)
    # multimark: GPU in the embedding only with the neural proposer (embed_device)
    assert (a.gpu_for_embed, a.gpu_for_detect, a.message_bits) == (method == "multimark", False, 24)
    assert a.embed_device({}) == "cpu"
    assert a.secondary_scores == {"nreg16": "score_nreg16", "nreg1024": "score_nreg1024",
                                  "decode": "score_decode"}  # fmt: skip
    assert a.supports("python") and not a.supports("java")
    assert method not in cfg.methods  # in the catalog, not in the default list
    assert a.env_name == "posthoc"
    assert a.source().pythonpath == REPO_ROOT / "build" / "patched" / "multimark"


@pytest.mark.parametrize("method", METHODS)
def test_yaml_profile_is_the_adapter_profile(cfg: ExperimentConfig, method: str) -> None:
    """Checks that the YAML defaults are the adapter profile and give the same hash as ``{}``.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: ``mcss`` or ``multimark``.
    """
    a = _adapter(cfg, method)
    assert flatten(a.default_hparams()) == a.PROFILE
    assert set(a.PROFILE) == set(NATIVE_NAMES)
    assert a.config_hash(a.default_hparams()) == a.config_hash({})


def test_profiles_follow_the_pipeline_table() -> None:
    """Checks the two profiles against the table of ``PIPELINE_metodo.md`` §3.11."""
    mm, mc = MultimarkAdapter.PROFILE, McssAdapter.PROFILE
    assert (mm["linking"], mm["mask"], mm["canonical"], mm["names.variant"]) == (
        "function_channel", "on", "kind", "V2")  # fmt: skip
    assert (mm["names.proposer"], mm["names.include_params"], mm["channels"]) == (
        "static", False, "extended")  # fmt: skip
    assert (mm["code.matrix"], mm["names.single_letter"], mm["names.module_level"]) == (
        "dmin4", "exclude", True)  # fmt: skip
    assert (mc["linking"], mc["mask"], mc["canonical"], mc["names.variant"]) == (
        "positional", "off", "paper", "V1")  # fmt: skip
    assert (mc["names.include_params"], mc["channels"], mc["names.module_level"]) == (
        True, "mcss8", True)  # fmt: skip
    assert (mc["code.matrix"], mc["names.single_letter"]) == ("random", "extend_except_loop")


@needs_library
def test_choices_and_names_match_the_library() -> None:
    """Checks that allowed values, native names and profiles are those of the library."""
    sys.path.insert(0, str(LIBRARY))
    try:
        from multimark import config as mc
        from multimark.channels import (
            CANONICAL_MODES,
            CHANNEL_SET_NAMES,
            NATURAL_FORMS_MODES,
            SAME_KIND_MODES,
        )
        from multimark.codec import MATRICES
        from multimark.linking import LINKING_MODES
        from multimark.names import (
            BITS_PER_NAME,
            NAME_VARIANTS,
            SINGLE_LETTER_MODES,
            SUFFIX_BY_TYPE_MODES,
        )
    finally:
        sys.path.remove(str(LIBRARY))
    assert CHOICES["t"] == mc.T_VALUES and CHOICES["mask"] == mc.MASK_MODES
    assert CHOICES["names.proposer"] == mc.PROPOSERS and CHOICES["voting"] == mc.VOTING_MODES
    assert CHOICES["linking"] == LINKING_MODES and CHOICES["canonical"] == CANONICAL_MODES
    assert CHOICES["names.variant"] == NAME_VARIANTS
    assert CHOICES["names.single_letter"] == SINGLE_LETTER_MODES
    assert CHOICES["names.bits_per_name"] == BITS_PER_NAME
    assert CHOICES["canonical.same_kind"] == SAME_KIND_MODES
    assert CHOICES["canonical.natural_forms"] == NATURAL_FORMS_MODES
    assert CHOICES["names.suffix_by_type"] == SUFFIX_BY_TYPE_MODES
    assert CHOICES["channels"] == CHANNEL_SET_NAMES and CHOICES["code.matrix"] == MATRICES
    fields = set(mc.Config.__dataclass_fields__)
    assert set(NATIVE_NAMES.values()) | {"message_bits", "registry_seed"} == fields
    # the adapter profiles are those of the library (since a4e6972 also the module: decision O
    # closed with true)
    a_mm = {NATIVE_NAMES[k]: v for k, v in MultimarkAdapter.PROFILE.items()}
    a_mc = {NATIVE_NAMES[k]: v for k, v in McssAdapter.PROFILE.items()}
    lib_mm, lib_mc = vars(mc.multimark_base()), vars(mc.mcss_profile())
    assert {k: lib_mc[k] for k in a_mc} == a_mc
    assert {k: lib_mm[k] for k in a_mm} == a_mm


def test_native_hparams_and_validation(cfg: ExperimentConfig) -> None:
    """Checks the native hyperparameters, nested and flat keys, and the refused values.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    a = _adapter(cfg, "multimark")
    native = a.to_native_hparams({"names": {"variant": "V1"}, "t": 4})
    assert native["names_variant"] == "V1" and native["t"] == 4
    assert native["message_bits"] == 24 and native["registry_seed"] == cfg.global_seed
    assert native == a.to_native_hparams({"names.variant": "V1", "t": 4})
    bad: list[dict[str, Any]] = [
        {"t": 3},
        {"names.variant": "V3"},
        {"names.include_params": 1},  # bool, not integer
        {"mask": True},
        {"color": "red"},
        {"names.proposer": "neural", "names.variant": "V1"},  # the proposer is only for V2/V2b
        {"voting": "weighted"},  # without channel_weights
        {"channel_weights": 3},
    ]
    for hp in bad:
        with pytest.raises(ConfigError):
            a.to_native_hparams(hp)
    a.to_native_hparams({"voting": "weighted", "channel_weights": "w.json"})
    for hp in ({"canonical.natural_forms": "const_left", "canonical": "paper"},
               {"names.suffix_by_type": "on", "canonical": "paper"},
               {"canonical.natural_forms": "zero"}, {"names.suffix_by_type": True}):  # fmt: skip
        with pytest.raises(ConfigError):
            a.to_native_hparams(hp)


def test_round4_options(cfg: ExperimentConfig) -> None:
    """Checks ``canonical.natural_forms`` and ``names.suffix_by_type`` (library 0664817).

    When off they do not enter the native hyperparameters (hashes unchanged at the same commit),
    when on they do; ``mcss`` refuses them.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    mm, mc = _adapter(cfg, "multimark"), _adapter(cfg, "mcss")
    for a in (mm, mc):
        native = a.to_native_hparams({})
        assert "canonical_natural_forms" not in native and "names_suffix_by_type" not in native
        explicit = {"canonical.natural_forms": "off", "names.suffix_by_type": "off"}
        assert a.config_hash(explicit) == a.config_hash({})
    for hp in ({"canonical.natural_forms": "const_left"},
               {"canonical.natural_forms": "const_left_zero"}, {"names.suffix_by_type": "on"},
               {"canonical.natural_forms": "off", "names.suffix_by_type": "on"}):  # fmt: skip
        native = mm.to_native_hparams(hp)
        for key, value in hp.items():
            if value != "off":
                assert native[NATIVE_NAMES[key]] == value
        assert mm.config_hash(hp) != mm.config_hash({})
        with pytest.raises(ConfigError, match="fixed"):
            mc.to_native_hparams(hp)
    both = {"canonical.natural_forms": "const_left", "names.suffix_by_type": "on"}
    assert len({mm.config_hash(both), mm.config_hash({"names.suffix_by_type": "on"}),
                mm.config_hash({"canonical.natural_forms": "const_left"})}) == 3  # fmt: skip


def test_neural_proposer(cfg: ExperimentConfig) -> None:
    """Checks ``names.proposer=neural`` (P3, MD31), only for ``multimark``.

    Model and ``dtype`` enter the native hyperparameters and the hash, path, cache and commit do
    not; with ``static`` the native hyperparameters are those of before; the embedding runs on GPU.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    mm, mc = _adapter(cfg, "multimark"), _adapter(cfg, "mcss")
    spec = cfg.models_catalog["qwen25_coder_1p5b"]
    assert spec.hf_repo == "Qwen/Qwen2.5-Coder-1.5B-Instruct" and spec.path.name == spec.snapshot
    assert spec.snapshot == "2e1fd397ee46e1388853d2af2c993145b0f1098a"
    b = {"names.bits_per_name": 2}
    static = mm.to_native_hparams(b)
    assert not {k for k in static if k.startswith("names_neural")}
    assert mm.config_hash({**b, "names.proposer": "static"}) == mm.config_hash(b)
    native = mm.to_native_hparams({**b, "names.proposer": "neural"})
    assert native["names_proposer"] == "neural"
    assert native["names_neural_model"] == f"{spec.hf_repo}@{spec.snapshot}"
    assert native["names_neural_dtype"] == "float32"
    assert native["names_neural_path"] == str(spec.path)
    assert native["names_neural_cache"] == str(mm.neural_cache_dir())
    assert mm.neural_cache_dir() == Path(cfg.paths.artifacts) / "_cache" / "multimark_neural_names"
    assert native["names_neural_library"] == "c" * 40
    neural_hash = mm.config_hash({**b, "names.proposer": "neural"})
    assert neural_hash != mm.config_hash(b)
    hashed = {k: v for k, v in native.items()
              if k not in ("registry_seed", "names_neural_path", "names_neural_cache",
                           "names_neural_library")}  # fmt: skip
    assert neural_hash == config_hash(hashed, "c" * 40)
    # another snapshot or another dtype changes the hash; another path does not
    other = spec.model_copy(update={"snapshot": "f" * 40, "path": spec.path.parent / ("f" * 40)})
    moved = spec.model_copy(update={"path": Path("/elsewhere") / spec.snapshot})
    for changed, same in ((other, False), (spec.model_copy(update={"dtype": "bfloat16"}), False),
                          (moved, True)):  # fmt: skip
        mm.neural_model = lambda changed=changed: changed  # type: ignore[method-assign,misc]
        assert (mm.config_hash({**b, "names.proposer": "neural"}) == neural_hash) is same
    del mm.neural_model
    assert mm.embed_device({**b, "names.proposer": "neural"}) == "cuda:0"
    assert mm.embed_device(b) == "cpu"
    with pytest.raises(ConfigError, match="fixed"):
        mc.to_native_hparams({"names.proposer": "neural"})
    with pytest.raises(ConfigError, match="V2/V2b"):
        mm.to_native_hparams({"names.proposer": "neural", "names.variant": "V1b"})
    mm.to_native_hparams({"names.proposer": "neural", "names.variant": "V2b"})


def test_config_hash_excludes_registry_seed(cfg: ExperimentConfig) -> None:
    """Checks that the ``config_hash`` leaves out ``registry_seed`` and differs between the methods.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    a = _adapter(cfg, "multimark")
    native = a.to_native_hparams({})
    expected = config_hash({k: v for k, v in native.items() if k != "registry_seed"}, "c" * 40)
    assert a.config_hash({}) == expected
    assert a.config_hash({}) != config_hash(native, "c" * 40)
    assert a.config_hash({}) != _adapter(cfg, "mcss").config_hash({})


def test_messages(cfg: ExperimentConfig) -> None:
    """Checks the 24-bit messages: deterministic, per method, also for the negatives.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    mm, mc = _adapter(cfg, "multimark"), _adapter(cfg, "mcss")
    model = cfg.models_catalog["qwen25_coder_7b"]
    m = mm.message_for(model, "humaneval/0", "python", 3)
    assert m is not None and len(m) == 24 and set(m) <= {"0", "1"}
    assert m == message_bits(cfg.global_seed, "multimark", "humaneval/0", "python",
                             model.model_id, 3)  # fmt: skip
    assert m == mm.message_for(model, "humaneval/0", "python", 3)
    assert m != mc.message_for(model, "humaneval/0", "python", 3)  # label per method
    assert mm.message_for(model, "humaneval/0", "python", None) is not None  # negatives


def test_bits_correct_comes_from_extra(cfg: ExperimentConfig) -> None:
    """Checks that ``bits_correct`` comes from ``extra`` and is ``None`` for a failed detection.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    a = _adapter(cfg, "multimark")

    def res(status: str, extra: dict[str, Any], score: float | None = 3.0) -> WorkerResult:
        """Returns a worker result with this status, ``extra`` and score.

        Args:
            status: Outcome reported by the worker.
            extra: Additional data returned by the shim.
            score: Value compared with the threshold.
        """
        return WorkerResult(item_id="x", sample_index=None, status=status, raw_output=None,
                            code=None, score=score, native_decision=None,
                            decoded_message="0" * 24, extra=extra)  # fmt: skip

    assert a.bits_correct(res("OK", {"bits_correct": 21})) == 21  # not int(score)
    assert a.bits_correct(res("OK", {"bits_correct": None})) is None
    assert a.bits_correct(res("FAILED", {"bits_correct": 21})) is None




def _request(cfg: ExperimentConfig, method: str, op: str) -> WorkerRequest:
    """Returns the worker request of a post-hoc method with the default profile.

    Args:
        cfg: Real configuration.
        method: ``mcss`` or ``multimark``.
        op: Operation of the request.
    """
    a = _adapter(cfg, method)
    model = cfg.models_catalog["qwen25_coder_7b"]
    return a.build_request(op, model, {}, "k1", {}, "", REPO_ROOT, "cpu")


def _shim(cfg: ExperimentConfig, method: str, op: str) -> Any:
    """Returns the shim of a post-hoc method, set up with the library of the submodule.

    Args:
        cfg: Real configuration.
        method: ``mcss`` or ``multimark``.
        op: Operation of the request.
    """
    sys.path.insert(0, str(LIBRARY))
    sys.path.insert(0, str(REPO_ROOT / "shims"))
    try:
        if method == "mcss":
            from bench_shims.mcss.__main__ import McssShim as Shim
        else:
            from bench_shims.multimark.__main__ import MultimarkShim as Shim
        shim = Shim()
        shim.setup(_request(cfg, method, op))
        return shim
    finally:
        sys.path.remove(str(LIBRARY))
        sys.path.remove(str(REPO_ROOT / "shims"))


def _item(code: str, message: str | None) -> WorkerItem:
    """Returns a worker item for this code and expected message.

    Args:
        code: Python source to mark or read.
        message: 24-bit payload the detector should find, or ``None``.
    """
    return WorkerItem(item_id="s1", language="python", seed=0, prompt_messages=None, code=code,
                      context_prompt=None, expected_message=message, n=1)  # fmt: skip


@needs_library
@pytest.mark.parametrize("method", METHODS)
def test_shim_round_trip(cfg: ExperimentConfig, method: str) -> None:
    """Checks embedding and detection of a synthetic fragment, and a low score on the plain code.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: ``mcss`` or ``multimark``.
    """
    sys.path.insert(0, str(LIBRARY))
    try:
        from multimark.synthetic import generate
    finally:
        sys.path.remove(str(LIBRARY))
    code = generate(7, n_statements=40, n_functions=2)
    message = "011010011100101011110000"
    shim = _shim(cfg, method, "embed")
    (embedded,) = shim.embed(_item(code, message))
    assert embedded.status == "OK" and embedded.code != code and embedded.error is None
    assert embedded.extra["n_sites"] >= 32 and embedded.extra["reason"] is None
    detected = shim.detect(_item(embedded.code, message))
    assert detected.status == "OK" and detected.decoded_message == message
    assert detected.extra["bits_correct"] == 24 and detected.score is not None
    assert detected.score > 5
    for field in ("n_votes", "n_sites_by_channel", "score_nreg16", "best_nreg1024", "sites",
                  "decode_status", "n_erasures", "library_version"):  # fmt: skip
        assert field in detected.extra
    assert detected.native_decision is True
    # On the unmarked code the score is low.
    plain = shim.detect(_item(code, message))
    assert plain.status == "OK" and plain.score < detected.score


@needs_library
def test_shim_failures(cfg: ExperimentConfig) -> None:
    """Checks the failures on code without sites, on broken code and without expected message.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    shim = _shim(cfg, "multimark", "embed")
    (none,) = shim.embed(_item("def f(*args):\n    return 3\n", "0" * 24))
    assert none.status == "FAILED" and none.error == "no_sites"
    (broken,) = shim.embed(_item("def (:\n", "0" * 24))
    assert broken.status == "FAILED" and broken.error == "syntax_error"
    det = shim.detect(_item("def f(*args):\n    return 3\n", "0" * 24))
    assert det.status == "FAILED" and det.error == "no_sites" and det.score is None
    with pytest.raises(ValueError, match="expected_message"):
        shim.detect(_item("x = 1\n", None))



PREVIOUS = "3c47a1fee86f4f37535e45aa6ca09787d56881be"
EMBED_SCRIPT = """
import json, sys
library, shims, method, payload = sys.argv[1:5]
sys.path[:0] = [library, shims]
from bench_contracts import WorkerItem, WorkerRequest
if method == "mcss":
    from bench_shims.mcss.__main__ import McssShim as Shim
else:
    from bench_shims.multimark.__main__ import MultimarkShim as Shim
import multimark
assert multimark.__file__.startswith(library), multimark.__file__
data = json.loads(open(payload, encoding="utf-8").read())
shim = Shim()
shim.setup(WorkerRequest.from_dict(data["request"]))
out = []
for item in data["items"]:
    (res,) = shim.embed(WorkerItem.from_dict(item))
    out.append({"status": str(res.status), "error": res.error, "code": res.code})
sys.stdout.write(json.dumps(out))
"""


def _fixture_programs() -> list[str]:
    """Returns the programs of the ``tiny`` fixture: prompt and canonical solution of HumanEval+."""
    path = REPO_ROOT / "tests" / "fixtures" / "tiny" / "humanevalplus.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r["prompt"] + r["canonical_solution"] for r in rows]


ROUND4_LIBRARY = "06648176cee2cf125ae8446381e4049929894cf9"


def _previous_library(dest: Path, commit: str = PREVIOUS) -> Path:
    """Returns a copy of the library at ``commit`` (``git archive`` of the submodule), or skips.

    Args:
        dest: Folder where the copy is extracted.
        commit: Hash of the library version to extract.
    """
    proc = subprocess.run(["git", "-C", str(LIBRARY), "archive", "--format=tar", commit],
                          capture_output=True, check=False)  # fmt: skip
    if proc.returncode != 0:
        pytest.skip(f"multimark {commit[:7]} not available in the submodule")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(dest, filter="data")
    return dest


def _embed_with(library: Path, cfg: ExperimentConfig, method: str, hp: dict[str, Any],
                codes: list[str], tmp: Path) -> list[dict[str, Any]]:  # fmt: skip
    """Marks the codes with a copy of the library in a separate process.

    Args:
        library: Copy of the library to import.
        cfg: Real configuration.
        method: ``mcss`` or ``multimark``.
        hp: Grid point used for every embedding.
        codes: Python sources to mark.
        tmp: Folder of the payload file.

    Returns:
        Status, error and code of every embedding.
    """
    a = _adapter(cfg, method)
    model = cfg.models_catalog["qwen25_coder_7b"]
    request = a.build_request("embed", model, hp, "k1", {}, "", REPO_ROOT, "cpu")
    items = [
        WorkerItem(
            item_id=f"s{i}",
            language="python",
            seed=0,
            prompt_messages=None,
            code=code,
            context_prompt=None,
            n=1,
            expected_message=message_bits(
                cfg.global_seed, method, f"p{i}", "python", model.model_id, i
            ),
        )
        for i, code in enumerate(codes)
    ]
    payload = tmp / f"{method}_{library.name}.json"
    data = {"request": request.to_dict(), "items": [it.to_dict() for it in items]}
    payload.write_text(json.dumps(data), encoding="utf-8")
    argv = [sys.executable, "-c", EMBED_SCRIPT, str(library), str(REPO_ROOT / "shims"), method,
            str(payload)]  # fmt: skip
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    result: list[dict[str, Any]] = json.loads(proc.stdout)
    return result


@needs_library
@pytest.mark.parametrize(
    ("method", "hp"), [("mcss", {}), ("multimark", {"names.bits_per_name": 2})]
)
def test_embed_is_identical_to_3c47a1f_with_options_off(
    cfg: ExperimentConfig, tmp_path: Path, method: str, hp: dict[str, Any]
) -> None:
    """Checks that with the round 4 options off the embedding of 0664817 equals that of 3c47a1f.

    The options are ``canonical.natural_forms`` and ``names.suffix_by_type``; the comparison is byte
    by byte, for ``mcss`` and ``multimark`` B.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
        method: ``mcss`` or ``multimark``.
        hp: Grid point used for every embedding.
    """
    previous = _previous_library(tmp_path / "mm_3c47a1f")
    codes = _fixture_programs()
    new = _embed_with(LIBRARY, cfg, method, hp, codes, tmp_path)
    old = _embed_with(previous, cfg, method, hp, codes, tmp_path)
    assert len(new) == len(old) == len(codes)
    changed = [r for r, c in zip(new, codes, strict=True) if r["code"] not in (None, c)]
    assert changed  # at least one marked sample: the comparison is not empty
    for a, b in zip(new, old, strict=True):
        assert (a["status"], a["error"]) == (b["status"], b["error"])
        assert (a["code"] or "").encode("utf-8") == (b["code"] or "").encode("utf-8")


_D = {"names.single_letter": "extend_except_loop", "canonical.same_kind": "binding_order",
      "names.bits_per_name": 2, "names.include_params": True}  # fmt: skip


@needs_library
@pytest.mark.parametrize(
    "hp",
    [{"names.bits_per_name": 2}, _D,
     {**_D, "names.suffix_by_type": "on", "canonical.natural_forms": "const_left_zero"}],
)  # fmt: skip
def test_static_embed_is_identical_to_round4_library(
    cfg: ExperimentConfig, tmp_path: Path, hp: dict[str, Any]
) -> None:
    """Checks that with the static proposer the P3 library embeds as 0664817 (round 4).

    The comparison is byte by byte, for r4_B, r4_D and r4_D_sfx_clz.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
        hp: Grid point used for every embedding.
    """
    previous = _previous_library(tmp_path / "mm_0664817", ROUND4_LIBRARY)
    codes = _fixture_programs()
    new = _embed_with(LIBRARY, cfg, "multimark", hp, codes, tmp_path)
    old = _embed_with(previous, cfg, "multimark", hp, codes, tmp_path)
    assert [r for r, c in zip(new, codes, strict=True) if r["code"] not in (None, c)]
    for a, b in zip(new, old, strict=True):
        assert (a["status"], a["error"]) == (b["status"], b["error"])
        assert (a["code"] or "").encode("utf-8") == (b["code"] or "").encode("utf-8")
