"""Metodi di P8 (ADR-020): ``multimark_m4`` … ``multimark_m24``.

- adapter: profili uguali a ``configs/method/multimark_m*.yaml``, copia separata
  ``build/patched/multimark_p8``, lunghezze e matrici di ``P8_LENGTHS``, valori fissati;
- hash: le 24 configurazioni (22 della campagna e 2 del controllo) con la libreria b2b6c18; a 24
  bit B e D con i nomi hanno gli hash congelati in P6 e B senza nomi quello dell'ablazione V0 di
  P4; gli hash nei commenti delle griglie e i punti dello sweep sono questi;
- semi: chiave di ``multimark``, messaggio atteso = ultime m cifre di quello di ``multimark``;
- ``message_bits`` coerente fra inserimento (iperparametri nativi), negativi
  (``DetectStage._input``), metriche (``MetricsStage._message_bits``) e lunghezza del messaggio;
- shim: esche con l'etichetta ``multimark``; con la copia ``multimark_p8`` (se c'è, cioè sul
  cluster dopo ``apply_patches.sh multimark_p8``) un giro di inserimento e rilevazione per ogni
  lunghezza e, a 24 bit con i nomi, codice marcato e rilevazione identici a ``multimark`` con la
  libreria del submodule (b2b6c18).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from bench_contracts import WorkerRequest

from bench.config.schema import ExperimentConfig
from bench.domain.enums import P8_METHODS, Source
from bench.domain.errors import ConfigError
from bench.domain.ids import derive_seed
from bench.domain.models import CodeSample
from bench.methods.adapters.multimark import NATIVE_NAMES, MultimarkAdapter, flatten
from bench.methods.adapters.multimark_p8 import (
    P8_ADAPTERS,
    P8_CAMPAIGN_LABELS,
    P8_CHECK_LABELS,
    P8_CONFIGS,
    P8_LENGTHS,
    MultimarkP8Adapter,
)
from bench.methods.base import KEY_MODULUS, MethodAdapter
from bench.pipeline.stages.detect import DetectStage
from bench.pipeline.stages.metrics import MetricsStage
from bench.pipeline.stages.watermark import make_adapter
from tests.conftest import REPO_ROOT
from tests.unit.test_inventory_scripts import LIBRARY, needs_library

LIBRARY_COMMIT = "b2b6c18ea5303ab134f84f11d8b1de1c2bb5ec5a"
P8_COPY = REPO_ROOT / "build" / "patched" / "multimark_p8"
MODEL = "qwen25_coder_7b"
# config_hash con la libreria b2b6c18 (stessi valori nei commenti di configs/hpo/multimark_m*.yaml).
P8_HASHES: dict[str, dict[str, str]] = {
    "multimark_m4": {"B_names": "7961f9ee6936", "B_nonames": "c1804ed080f9",
                     "D_names": "2fae2cb65483", "D_nonames": "2205ff591dd6"},
    "multimark_m8": {"B_names": "d16384426cab", "B_nonames": "f84d684b2c1c",
                     "D_names": "f02de32093e7", "D_nonames": "0a12cdd025be"},
    "multimark_m12": {"B_names": "cde12757ce95", "B_nonames": "b0094c7f04d9",
                      "D_names": "7167fe916b33", "D_nonames": "b1699a8a779a"},
    "multimark_m16": {"B_names": "6f9a04f5ce1c", "B_nonames": "64e95af53ec8",
                      "D_names": "62302c3cc1cb", "D_nonames": "55f6ea84dfb5"},
    "multimark_m20": {"B_names": "74aeff61077a", "B_nonames": "6cce6fd36009",
                      "D_names": "37b4199fc5d2", "D_nonames": "d7d917842c7b"},
    "multimark_m24": {"B_names": "e52b040770df", "B_nonames": "ebeb5a0753cd",
                      "D_names": "3fed1f1c1e24", "D_nonames": "21aaf172f06d"},
}  # fmt: skip
P4_V0 = "ebeb5a0753cd"  # ablazione V0 di P4 (configs/hpo/multimark.yaml)


@pytest.fixture
def commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: LIBRARY_COMMIT)


def _adapter(cfg: ExperimentConfig, method: str) -> Any:
    adapter = make_adapter(cfg, method)
    assert isinstance(adapter, MultimarkP8Adapter)
    return adapter


# ---------------------------------------------------------------- adapter e configurazioni


def test_methods_lengths_and_copy(cfg: ExperimentConfig) -> None:
    assert set(P8_ADAPTERS) == P8_METHODS == {f"multimark_m{m}" for m in P8_LENGTHS}
    assert set(P8_CAMPAIGN_LABELS) == P8_METHODS
    assert sum(len(v) for v in P8_CAMPAIGN_LABELS.values()) == 22
    for m, (parity, matrix) in P8_LENGTHS.items():
        name = f"multimark_m{m}"
        cls = P8_ADAPTERS[name]
        assert cls.name == name and cls.message_bits == m and parity == cls.PARITY_BITS
        assert cls.PROFILE == {**MultimarkAdapter.PROFILE, "code.matrix": matrix}
        method_cfg = cfg.methods_catalog[name]
        assert method_cfg.patched_dir == "build/patched/multimark_p8"
        assert method_cfg.submodule == "third_party/multimark" and method_cfg.env == "posthoc"
        assert method_cfg.supported_languages == ["python"]
        a = _adapter(cfg, name)
        assert flatten(a.default_hparams()) == a.PROFILE
        assert set(a.PROFILE) == set(NATIVE_NAMES)
    # nessun metodo di P8 nei metodi di default (lanci di Simone e dei cinque invariati)
    assert not set(cfg.methods) & P8_METHODS


def test_native_hparams(cfg: ExperimentConfig, commit: None) -> None:
    mm = make_adapter(cfg, "multimark")
    for m, (parity, matrix) in P8_LENGTHS.items():
        a = _adapter(cfg, f"multimark_m{m}")
        for label, hp in P8_CONFIGS.items():
            native = a.to_native_hparams(hp)
            assert native["message_bits"] == m and native["code_matrix"] == matrix
            assert native["t"] == 2 and native["names_proposer"] == "static"
            if parity is None:
                assert "parity_bits" not in native  # omesso: 4t = 8, come P6
            else:
                assert native["parity_bits"] == parity
            if m == 24:  # stessi nativi di multimark (P6) per tutte le etichette
                assert native == mm.to_native_hparams(hp), label
    # i nativi di multimark non cambiano (nessuna chiave nuova, 24 bit)
    assert "parity_bits" not in mm.to_native_hparams({})
    assert mm.to_native_hparams({})["message_bits"] == 24


def test_fixed_values_and_choices(cfg: ExperimentConfig) -> None:
    m4, m12 = _adapter(cfg, "multimark_m4"), _adapter(cfg, "multimark_m12")
    with pytest.raises(ConfigError, match="code.matrix is fixed"):
        m4.to_native_hparams({"code.matrix": "dmin4"})
    with pytest.raises(ConfigError, match="code.matrix is fixed"):
        m12.to_native_hparams({"code.matrix": "maxdist"})
    with pytest.raises(ConfigError, match="code.matrix must be one of"):
        m4.to_native_hparams({"code.matrix": "other"})
    with pytest.raises(ConfigError, match="t is fixed"):
        m4.to_native_hparams({"t": 4})
    with pytest.raises(ConfigError, match="names.proposer is fixed"):
        m4.to_native_hparams({"names.proposer": "neural", "names.variant": "V2"})
    with pytest.raises(ConfigError, match="bits_per_name=2 requires"):
        m4.to_native_hparams({"names.variant": "V0", "names.bits_per_name": 2})
    with pytest.raises(ConfigError, match="unknown hyperparameters"):
        m4.to_native_hparams({"parity_bits": 3})  # la lunghezza è del metodo, non della griglia
    # multimark resta con le matrici della libreria b2b6c18
    with pytest.raises(ConfigError, match="code.matrix must be one of"):
        make_adapter(cfg, "multimark").to_native_hparams({"code.matrix": "maxdist"})


# ---------------------------------------------------------------- hash


def _grid_comments(method: str) -> list[str]:
    text = (REPO_ROOT / "configs" / "hpo" / f"{method}.yaml").read_text(encoding="utf-8")
    return re.findall(r"^  - \{.*\}  # ([0-9a-f]{12})$", text, flags=re.M)


def test_config_hashes(cfg: ExperimentConfig, commit: None) -> None:
    got = {
        name: {label: _adapter(cfg, name).config_hash(hp) for label, hp in P8_CONFIGS.items()}
        for name in P8_ADAPTERS
    }
    assert got == P8_HASHES
    registry = yaml.safe_load((REPO_ROOT / "configs/freeze/posthoc.yaml").read_text("utf-8"))
    assert registry["library_commit"] == LIBRARY_COMMIT
    frozen = registry["methods"]["multimark"]
    m24 = P8_HASHES["multimark_m24"]
    assert m24["B_names"] == frozen["prudent"] and m24["D_names"] == frozen["high_capacity"]
    assert m24["B_nonames"] == P4_V0
    campaign = [P8_HASHES[n][label] for n, labels in P8_CAMPAIGN_LABELS.items() for label in labels]
    assert len(campaign) == len(set(campaign)) == 22
    p6 = {h for labels in registry["methods"].values() for h in labels.values()}
    assert not set(campaign) & p6
    for name, hashes in P8_HASHES.items():  # commenti della griglia nello stesso ordine
        assert _grid_comments(name) == [hashes[label] for label in P8_CONFIGS]


def test_sweep_points_are_the_grid(cfg: ExperimentConfig, commit: None) -> None:
    from bench.hpo.grid import sweep_points

    for name, hashes in P8_HASHES.items():
        points = sweep_points(cfg, name, ("candidate",))
        assert sorted(h for h, _ in points) == sorted(hashes.values())
    assert set(P8_CHECK_LABELS) <= set(P8_CONFIGS)
    assert set(P8_CAMPAIGN_LABELS["multimark_m24"]) == set(P8_CONFIGS) - set(P8_CHECK_LABELS)


# ---------------------------------------------------------------- semi e message_bits


def test_keys_and_messages(cfg: ExperimentConfig) -> None:
    mm = make_adapter(cfg, "multimark")
    model = cfg.models_catalog[MODEL]
    for name, cls in P8_ADAPTERS.items():
        a = _adapter(cfg, name)
        m = cls.message_bits
        assert isinstance(m, int)
        assert a.key("k1") == mm.key("k1") and a.key("k2") == mm.key("k2")
        assert a.key("k1") == derive_seed(cfg.global_seed, "wm-key", "multimark", "k1") % (
            KEY_MODULUS
        )
        for index in (3, None):  # positivi e negativi
            msg = a.message_for(model, "humaneval/0", "python", index)
            full = mm.message_for(model, "humaneval/0", "python", index)
            value = derive_seed(cfg.global_seed, "multimark-msg", "humaneval/0", "python",
                                model.model_id, index)  # fmt: skip
            assert msg == full[-m:] == format(value % 2**m, f"0{m}b")
            assert len(msg) == m


def _human(code: str = "x = 1\n") -> CodeSample:
    return CodeSample(
        sample_id="h1", problem_key="humaneval/0", dataset="humanevalplus", language="python",
        level="L1", split="test", source=Source.HUMAN, model_id=None, method=None,
        config_hash=None, key_id=None, sample_index=7, seed=None, raw_output=None, code=code,
        extraction_ok=True, embed_status=None, expected_message=None, parent_id=None,
        attack_id=None, attack_params_hash=None, attack_status=None, contamination_risk=False,
    )  # fmt: skip


def test_message_bits_consistent_across_stages(cfg: ExperimentConfig, commit: None) -> None:
    model = cfg.models_catalog[MODEL]
    det, met = DetectStage(cfg), MetricsStage(cfg)
    for name, cls in P8_ADAPTERS.items():
        a = _adapter(cfg, name)
        m = cls.message_bits
        native = a.to_native_hparams(P8_CONFIGS["B_nonames"])
        assert native["message_bits"] == m == met._message_bits(name)
        # negativi: il messaggio atteso dell'item di rilevazione (detect.py, _input)
        neg = det._input(a, model, None, {}, _human(), "neg_human")
        assert neg.expected_message == a.message_for(model, "humaneval/0", "python", 7)
        assert len(neg.expected_message) == m
    assert met._message_bits("multimark") == 24  # P6 invariato


# ---------------------------------------------------------------- shim


def test_shim_uses_p6_decoy_label(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(REPO_ROOT / "shims"))
    try:
        import importlib

        from bench_shims.multimark.shim_base import PosthocShim

        calls: list[dict[str, Any]] = []

        def fake_setup(self: Any, request: Any) -> None:
            self._detect = lambda *a, **k: calls.append(k) or "res"

        monkeypatch.setattr(PosthocShim, "setup", fake_setup)
        for name in P8_ADAPTERS:
            module = importlib.import_module(f"bench_shims.{name}.__main__")
            shim_cls = next(
                v for k, v in vars(module).items() if k.endswith("Shim") and k != "P8Shim"
            )
            assert shim_cls.method == name
            shim = shim_cls()
            shim.setup(None)
            assert shim._detect("code", "0101", 1, None, registry_seed=1, method=name) == "res"
            assert calls[-1]["method"] == "multimark"
    finally:
        sys.path.remove(str(REPO_ROOT / "shims"))


ROUND_TRIP = r"""
import json, sys
from bench_contracts import WorkerItem, WorkerRequest
import importlib
spec = json.loads(sys.stdin.read())
import multimark
from multimark.synthetic import generate
out = {"library": multimark.__file__}
code = generate(7, n_statements=60, n_functions=3)
for case in spec["cases"]:
    module = importlib.import_module(case["shim"])
    shim = getattr(module, case["cls"])()
    shim.setup(WorkerRequest.from_dict(case["request"]))
    item = WorkerItem(item_id="s1", language="python", seed=0, prompt_messages=None, code=code,
                      context_prompt=None, expected_message=case["message"], n=1)
    (emb,) = shim.embed(item)
    det = shim.detect(WorkerItem(item_id="s1", language="python", seed=0, prompt_messages=None,
                                 code=emb.code, context_prompt=None,
                                 expected_message=case["message"], n=1))
    out[case["id"]] = {"embed_status": str(emb.status), "code": emb.code,
                       "codeword_length": emb.extra.get("codeword_length"),
                       "detect_status": str(det.status), "score": det.score,
                       "decoded": det.decoded_message, "extra": det.extra}
print(json.dumps(out, sort_keys=True, default=str))
"""


def _request(cfg: ExperimentConfig, method: str, hp: dict[str, Any], op: str) -> dict[str, Any]:
    a = make_adapter(cfg, method)
    model = cfg.models_catalog[MODEL]
    req: WorkerRequest = a.build_request(op, model, hp, "k1", {}, "", REPO_ROOT, "cpu")
    return req.to_dict()


def _run(library: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Shim in un processo a parte con ``library`` nel ``PYTHONPATH`` (le due copie della
    libreria hanno lo stesso nome di pacchetto)."""
    init = sys.modules["bench_contracts"].__file__
    assert init is not None
    contracts = Path(init).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(library), str(REPO_ROOT / "shims"), str(contracts)])
    proc = subprocess.run([sys.executable, "-c", ROUND_TRIP], input=json.dumps(spec), env=env,
                          capture_output=True, text=True, check=False, timeout=600)  # fmt: skip
    assert proc.returncode == 0, proc.stderr[-3000:]
    out: dict[str, Any] = json.loads(proc.stdout)
    assert Path(out["library"]).resolve().is_relative_to(library.resolve())
    return out


needs_p8_copy = pytest.mark.skipif(
    not (P8_COPY / "multimark" / "codec.py").is_file(),
    reason="build/patched/multimark_p8 not built (scripts/apply_patches.sh multimark_p8)",
)


@needs_p8_copy
def test_p8_copy_round_trip(cfg: ExperimentConfig, commit: None) -> None:
    """Ogni lunghezza, con e senza nomi: inserimento OK su un programma con molti siti,
    ``codeword_length`` = m + p, rilevazione con il messaggio giusto e tutti i bit."""
    model = cfg.models_catalog[MODEL]
    cases = []
    for name, cls in P8_ADAPTERS.items():
        a = _adapter(cfg, name)
        message = a.message_for(model, "humaneval/0", "python", 3)
        for label in ("B_names", "B_nonames"):
            cases.append({
                "id": f"{name}/{label}", "shim": f"bench_shims.{name}.__main__",
                "cls": f"MultimarkM{cls.message_bits}Shim", "message": message,
                "request": _request(cfg, name, P8_CONFIGS[label], "embed"),
            })  # fmt: skip
    out = _run(P8_COPY, {"cases": cases})
    for name, cls in P8_ADAPTERS.items():
        m = cls.message_bits
        assert isinstance(m, int)
        parity = P8_LENGTHS[m][0]
        for label in ("B_names", "B_nonames"):
            r = out[f"{name}/{label}"]
            assert r["codeword_length"] == m + (8 if parity is None else parity), (name, label)
            assert r["embed_status"] == "OK" and r["detect_status"] == "OK", (name, label)
            assert len(r["decoded"]) == m and r["extra"]["bits_correct"] == m, (name, label)
            if label == "B_nonames":
                assert r["extra"]["n_name_sites"] == 0  # V0: solo siti strutturali


@needs_library
@needs_p8_copy
def test_p8_copy_at_24_bits_is_p6(cfg: ExperimentConfig, commit: None) -> None:
    """A 24 bit con i nomi (B e D): codice marcato, punteggio, decodifica ed esche identici a
    ``multimark`` con la libreria del submodule (b2b6c18) e lo shim di P6."""
    mm = make_adapter(cfg, "multimark")
    message = mm.message_for(cfg.models_catalog[MODEL], "humaneval/0", "python", 3)
    p6, p8 = [], []
    for label in P8_CHECK_LABELS:
        hp = P8_CONFIGS[label]
        p6.append(
            {
                "id": label,
                "shim": "bench_shims.multimark.__main__",
                "cls": "MultimarkShim",
                "message": message,
                "request": _request(cfg, "multimark", hp, "embed"),
            }
        )
        p8.append(
            {
                "id": label,
                "shim": "bench_shims.multimark_m24.__main__",
                "cls": "MultimarkM24Shim",
                "message": message,
                "request": _request(cfg, "multimark_m24", hp, "embed"),
            }
        )
    a, b = _run(LIBRARY, {"cases": p6}), _run(P8_COPY, {"cases": p8})
    for label in P8_CHECK_LABELS:
        assert a[label]["embed_status"] == "OK"
        assert a[label] == b[label], label
