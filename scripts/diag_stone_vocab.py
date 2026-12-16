"""Checks on the STONE score with the GPU (Milestone 8, before the HPO). gpuq job, about 1 h.

Usage (with bench-core, on an NVIDIA node; full command given with the instructions of M8):
    python scripts/diag_stone_vocab.py [--artifacts DIR] [--out DIR] [--n 100] [--n-problems 20]

Two tests, both with the chain of the framework (adapter, worker and STONE shim, no patch); the
only difference is the ``vocab_size`` passed to the shim, which already reads it from the
hyperparameters:

1. **Vocabulary** (Qwen, Python/Java/C++): a sample of M7 positives, of native and of integration
   human negatives, scored again with ``vocab_size`` 50,272 (authors, ``run.py``) and with the
   vocabulary of the generator (D15). It compares official z, fraction of green tokens among the
   non-syntax ones, and AUROC. The counts of syntax and non-syntax tokens do not depend on the
   vocabulary.
2. **Configuration of the authors** (Qwen, Python): 20 HumanEval+ and 20 MBPP+ dev problems,
   5 samples each, generated with ``vocab_size`` 50,272, γ = 0.5 and the δ of the repository (0.5
   for HumanEval, 1.0 for MBPP+); AUROC of the official z against the canonical solutions of the
   same problems, as ``run.py`` does.

Everything is written outside the artifacts of the benchmark (``--out``, default
``$WMB/tmp/diag_stone``).

Attributes:
    WMB: Root of the benchmark on the cluster, from the ``WMB`` environment variable.
    MODEL: Model of the tests.
    LANGS: Languages of the vocabulary test.
    AUTHORS_VOCAB: Vocabulary size used by the authors.
    INTEGRATION: Datasets of the integration negatives.
    AUTHORS_DELTA: δ of each dataset in ``run.sh`` of the repository.
    MIN_GROUP: Minimum number of scores per group for the AUROC.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bench.config.builder import load_experiment
from bench.domain.models import Problem
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.methods.adapters.stone import StoneAdapter
from bench.methods.base import DetectInput
from bench.pipeline.stages.generate_baseline import decoding_for
from bench.pipeline.stages.watermark import KEY_ID, WORKER_FACTORY

WMB = os.environ.get("WMB", "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench")
MODEL = "qwen25_coder_7b"
LANGS = ["python", "java", "cpp"]
AUTHORS_VOCAB = 50272
INTEGRATION = {"codesearchnet", "thestack_cpp"}
AUTHORS_DELTA = {"humanevalplus": 0.5, "mbppplus": 1.0}
MIN_GROUP = 5


class VocabStone(StoneAdapter):
    """STONE with an explicit ``vocab_size`` in the hyperparameters (only for this diagnosis)."""

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Converts the hyperparameters as STONE does, then sets ``vocab_size`` from ``hp``.

        Args:
            hp: Hyperparameters, possibly with ``vocab_size``.

        Returns:
            The native hyperparameters.
        """
        vocab = hp.get("vocab_size")
        native = super().to_native_hparams({k: v for k, v in hp.items() if k != "vocab_size"})
        native["vocab_size"] = vocab
        return native


def auroc(pos: list[float], neg: list[float]) -> float:
    """Computes the AUROC of positives against negatives, without missing values.

    Args:
        pos: Scores of the positives.
        neg: Scores of the negatives.

    Returns:
        The AUROC, or NaN if a group has fewer than ``MIN_GROUP`` scores.
    """
    p = [x for x in pos if x is not None and not math.isnan(x)]
    n = [x for x in neg if x is not None and not math.isnan(x)]
    if len(p) < MIN_GROUP or len(n) < MIN_GROUP:
        return math.nan
    labels = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
    return float(roc_auc_score(labels, np.array(p + n)))


def score_rows(results: list[Any]) -> list[dict[str, float]]:
    """Extracts the scores of each detection result.

    Args:
        results: Detection results.

    Returns:
        The official z, ``z_nonsyntax`` and the fraction of green non-syntax tokens of each
        result.
    """
    rows = []
    for r in results:
        extra = r.extra or {}
        n_ns = float(extra.get("n_nonsyntax") or 0)
        rows.append(
            {
                "z": float(r.score) if r.score is not None else math.nan,
                "z_ns": float(extra["z_nonsyntax"])
                if extra.get("z_nonsyntax") is not None
                else math.nan,
                "green": float(extra.get("n_green_nonsyntax") or 0) / n_ns if n_ns else math.nan,
            }
        )
    return rows


class Diag:
    """Runs the two tests with the ``VocabStone`` adapter.

    Attributes:
        cfg: Configuration of the experiment.
        adapter: STONE adapter with an explicit ``vocab_size``.
        model: Model of the tests.
        root: Root of the artifacts.
        out: Output folder.
        decoding: Neutral L1 decoding with the dtype of the model.
    """

    def __init__(self, artifacts: Path, out: Path) -> None:
        """Loads the configuration and builds the adapter.

        Args:
            artifacts: Root of the artifacts.
            out: Output folder.
        """
        self.cfg = load_experiment(["paths=cluster", "stage=watermark"])
        method_cfg = self.cfg.methods_catalog["stone"]
        self.adapter = VocabStone(
            method_cfg, self.cfg, WORKER_FACTORY(self.cfg, method_cfg.worker_timeout_s)
        )
        self.model = self.cfg.models_catalog[MODEL]
        self.root = artifacts
        self.out = out
        decoding = decoding_for(self.cfg, "L1")
        self.decoding = {**neutral_settings(decoding), "torch_dtype": self.model.dtype}

    def detect(self, name: str, codes: list[tuple[str, str]], lang: str, hp: dict[str, Any]) -> Any:
        """Scores codes with STONE.

        Args:
            name: Subfolder of the run.
            codes: Sample id and code of each sample.
            lang: Language.
            hp: Hyperparameters.

        Returns:
            The scores of each sample.
        """
        inputs = [DetectInput(item_id=i, language=lang, code=c) for i, c in codes]
        results = self.adapter.detect_codes(
            inputs, hp, self.model, KEY_ID, self.decoding, self.out / name, "cuda:0"
        )
        return score_rows(results)

    def _cfg_hash(self) -> str:
        """Returns the only STONE configuration watermarked for the model."""
        folder = self.root / "watermarked" / "stone" / MODEL
        (cfg,) = (p.name for p in folder.iterdir())
        return cfg

    def vocabulary(self, n: int) -> None:
        """Runs test 1: the vocabulary of the authors against that of the generator.

        Args:
            n: Samples per group.
        """
        sys.stdout.write("##### 1. vocabolario: 50.272 (autori) contro generatore (D15), Qwen\n")
        cfg_hash = self._cfg_hash()
        for lang in LANGS:
            pos = pd.read_parquet(
                self.root / "watermarked" / "stone" / MODEL / cfg_hash / f"L1_{lang}_dev.parquet"
            )
            pos = pos[pos["embed_status"] == "OK"]
            native = pd.read_parquet(self.root / "data" / "negatives" / f"L1_{lang}_native.parquet")
            native = native[native["split"] == "dev"]
            integ = pd.read_parquet(
                self.root / "data" / "negatives" / f"L1_{lang}_integration_dev.parquet"
            )
            groups = {
                "positives": pos.sample(min(n, len(pos)), random_state=0),
                "human_native": native.sample(min(n, len(native)), random_state=0),
                "human_integration": integ.sample(min(n, len(integ)), random_state=0),
            }
            for vocab in (AUTHORS_VOCAB, None):
                hp = {"gamma": 0.5, "delta": 1.0, "vocab_size": vocab}
                tag = f"v{vocab or 'gen'}"
                scored = {
                    g: self.detect(
                        f"vocab/{lang}/{tag}/{g}",
                        list(zip(df["sample_id"], df["code"], strict=True)),
                        lang,
                        hp,
                    )
                    for g, df in groups.items()
                }
                sys.stdout.write(f"\n{lang} vocab_size={vocab or 'len(tokenizer)'}\n")
                for g, rows in scored.items():
                    z = np.nanmedian([r["z"] for r in rows])
                    green = np.nanmedian([r["green"] for r in rows])
                    sys.stdout.write(
                        f"  {g:<18} n={len(rows):>4} median z_uff {z:7.2f}  verdi_ns {green:.3f}\n"
                    )
                for g in ("human_native", "human_integration"):
                    a_off = auroc(
                        [r["z"] for r in scored["positives"]], [r["z"] for r in scored[g]]
                    )
                    a_ns = auroc(
                        [r["z_ns"] for r in scored["positives"]], [r["z_ns"] for r in scored[g]]
                    )
                    sys.stdout.write(
                        f"  AUROC positives vs {g:<18} z_uff {a_off:.3f}  z_nonsyntax {a_ns:.3f}\n"
                    )

    def authors(self, n_problems: int) -> None:
        """Runs test 2: the configuration of the authors against the canonical solutions.

        The negatives are the human code of ``run.py`` for the same problems (HumanEval+:
        prompt + canonical solution; MBPP+: canonical solution).

        Args:
            n_problems: Problems per dataset.
        """
        sys.stdout.write(
            "\n##### 2. configurazione degli autori: vocab 50.272, γ 0,5, δ del repository, "
            "5 campioni, contro le soluzioni canoniche\n"
        )
        table = pd.read_parquet(self.root / "data" / "problems" / "L1_python.parquet")
        table = table[table["split"] == "dev"].sort_values("problem_key")
        prompts = PromptBuilder.from_config(self.cfg.prompt)
        pooled: dict[str, list[float]] = {"pos": [], "neg": [], "pos_ns": [], "neg_ns": []}
        for dataset, delta in AUTHORS_DELTA.items():
            rows = table[table["dataset"] == dataset].head(n_problems).to_dict(orient="records")
            problems = [Problem.model_validate(r) for r in rows]
            hp = {"gamma": 0.5, "delta": delta, "vocab_size": AUTHORS_VOCAB}
            run = self.adapter.embed_from_prompts(
                problems,
                hp,
                self.model,
                KEY_ID,
                self.decoding,
                5,
                prompts,
                self.out / "authors" / dataset / "embed",
            )
            marked = [(s.sample_id, s.code) for s in run.samples if s.code.strip()]
            keys = {p.problem_key for p in problems}
            native = pd.read_parquet(self.root / "data" / "negatives" / "L1_python_native.parquet")
            native = native[native["problem_key"].isin(keys)]
            canonical = list(zip(native["sample_id"], native["code"], strict=True))
            pos = self.detect(f"authors/{dataset}/pos", marked, "python", hp)
            neg = self.detect(f"authors/{dataset}/neg", canonical, "python", hp)
            a_off = auroc([r["z"] for r in pos], [r["z"] for r in neg])
            a_ns = auroc([r["z_ns"] for r in pos], [r["z_ns"] for r in neg])
            sys.stdout.write(
                f"{dataset:<14} δ={delta} marked={len(pos)} canonical={len(neg)}"
                f"  AUROC z_uff {a_off:.3f}  z_nonsyntax {a_ns:.3f}"
                f"  median z_uff marked {np.nanmedian([r['z'] for r in pos]):.2f}"
                f" canonical {np.nanmedian([r['z'] for r in neg]):.2f}\n"
            )
            pooled["pos"] += [r["z"] for r in pos]
            pooled["neg"] += [r["z"] for r in neg]
            pooled["pos_ns"] += [r["z_ns"] for r in pos]
            pooled["neg_ns"] += [r["z_ns"] for r in neg]
        sys.stdout.write(
            f"pooled          AUROC z_uff {auroc(pooled['pos'], pooled['neg']):.3f}"
            f"  z_nonsyntax {auroc(pooled['pos_ns'], pooled['neg_ns']):.3f}\n"
        )


def main() -> None:
    """Runs the two tests."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default=f"{WMB}/artifacts")
    parser.add_argument("--out", default=f"{WMB}/tmp/diag_stone")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--n-problems", type=int, default=20)
    args = parser.parse_args()
    diag = Diag(Path(args.artifacts), Path(args.out))
    diag.vocabulary(args.n)
    diag.authors(args.n_problems)


if __name__ == "__main__":
    main()
