"""Checks of Milestone 7 on L1 dev.

Usage (with bench-core):
    python scripts/check_m7.py [--artifacts DIR]

1. Missing cells: for each expected method, model and language, it says which artifacts of the
   watermark, execute, detect, calibrate and metrics stages exist and are complete.
2. MCGMark: execution statuses of the watermarked samples and of the twin baseline (to explain the
   drop of Pass@1), with the number of watermarked sites per embedding status.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

DEFAULT_ARTIFACTS = "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/artifacts"
MODELS = ["qwen25_coder_7b", "deepseek_coder_6p7b"]
LANGS = {
    "sweet": ["python", "java", "cpp", "javascript"],
    "stone": ["python", "java", "cpp"],
    "mcgmark": ["python"],
    "promptmark": ["python"],
    "acw": ["python"],
}
TWIN = {"mcgmark"}


def _status(path: Path) -> str:
    """Returns the status of an artifact from its manifest.

    Args:
        path: Path of the artifact.

    Returns:
        The status in the manifest, ``MISSING`` without manifest, ``?`` without status.
    """
    manifest = Path(f"{path}.manifest.json")
    if not manifest.is_file():
        return "MISSING"
    return str(json.loads(manifest.read_text(encoding="utf-8")).get("status", "?"))


_DEFAULTS: dict[str, str] = {}


def _default_hash(method: str) -> str:
    """Returns the hash of the default configuration of the method (the one of M7).

    From M8 on, ``watermarked/<method>/<model>/`` also holds the configurations of the HPO grid:
    M7 is only about the default. The hashes of all methods are computed once and cached.

    Args:
        method: Name of the method.

    Returns:
        The configuration hash.
    """
    if method not in _DEFAULTS:
        from bench.config.builder import load_experiment
        from bench.pipeline.stages.watermark import make_adapter

        cfg = load_experiment(["paths=cluster", "stage=watermark"])
        for name in LANGS:
            adapter = make_adapter(cfg, name)
            _DEFAULTS[name] = adapter.config_hash(adapter.default_hparams())
    return _DEFAULTS[method]


def _cfg(root: Path, method: str, model: str) -> str | None:
    """Returns the default configuration of the method, if its watermarked samples exist.

    Args:
        root: Root of the artifacts.
        method: Name of the method.
        model: Model identifier.

    Returns:
        The configuration hash, or ``None`` if its folder is missing.
    """
    cfg_hash = _default_hash(method)
    return cfg_hash if (root / "watermarked" / method / model / cfg_hash).is_dir() else None


def cells(root: Path) -> None:
    """Prints, for each cell, the artifacts that are missing or not complete.

    Args:
        root: Root of the artifacts.
    """
    sys.stdout.write("##### artefatti per cella (L1 dev)\n")
    for method, langs in LANGS.items():
        for model in MODELS:
            cfg = _cfg(root, method, model)
            if cfg is None or "," in cfg:
                sys.stdout.write(f"{method} {model}: watermarked config {cfg}\n")
                continue
            for lang in langs:
                name = f"L1_{lang}_dev.parquet"
                refs = {
                    "watermark": root / "watermarked" / method / model / cfg / name,
                    "exec_marked": root / "execution/llm_watermarked" / method / model / cfg / name,
                    "det_pos": root / "detection" / method / model / cfg / "positives" / name,
                    "det_human": root / "detection" / method / model / cfg / "neg_human" / name,
                    "det_llm": root / "detection" / method / model / cfg / "neg_llm" / name,
                    "threshold": root / "thresholds" / method / model / lang / f"{cfg}.json",
                    "metrics": root / "metrics" / method / model / cfg / name,
                }
                if method in TWIN:
                    refs["exec_twin"] = (
                        root / "execution/baseline_twin" / method / model / cfg / name
                    )
                    refs["det_twin"] = (
                        root / "detection" / method / model / cfg / "neg_llm_twin" / name
                    )
                states = {k: _status(v) for k, v in refs.items()}
                bad = {k: v for k, v in states.items() if v != "complete"}
                verdict = "ok" if not bad else " ".join(f"{k}={v}" for k, v in bad.items())
                sys.stdout.write(f"{method:<10} {model:<20} {lang:<10} {verdict}\n")


def mcgmark(root: Path) -> None:
    """Prints the execution statuses of MCGMark, crossed with the embedding status.

    Args:
        root: Root of the artifacts.
    """
    sys.stdout.write("\n##### MCGMark: stati di esecuzione (marcati e gemella)\n")
    for model in MODELS:
        cfg = _cfg(root, "mcgmark", model)
        if cfg is None or "," in cfg:
            continue
        name = "L1_python_dev.parquet"
        marked = root / "execution/llm_watermarked/mcgmark" / model / cfg / name
        twin = root / "execution/baseline_twin/mcgmark" / model / cfg / name
        samples = root / "watermarked/mcgmark" / model / cfg / name
        for label, path in (("marked", marked), ("twin", twin)):
            if path.is_file():
                counts = pd.read_parquet(path)["status"].value_counts().to_dict()
                sys.stdout.write(f"{model} {label}: {counts}\n")
        if marked.is_file() and samples.is_file():
            ex = pd.read_parquet(marked)[["sample_id", "status"]]
            wm = pd.read_parquet(samples)
            cols = [c for c in ("sample_id", "embed_status", "n_sites", "extraction_ok") if c in wm]
            df = ex.merge(wm[cols], on="sample_id", how="left")
            table = pd.crosstab(df["embed_status"], df["status"])
            sys.stdout.write(f"{model} marked, embed_status x exec status:\n{table}\n")
            if "n_sites" in df:
                means = df.groupby("status")["n_sites"].mean().round(2).to_dict()
                sys.stdout.write(f"{model} marked, mean n_sites by exec status: {means}\n")


def main() -> None:
    """Runs the checks on the cells and on MCGMark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    root = Path(args.artifacts)
    cells(root)
    mcgmark(root)


if __name__ == "__main__":
    main()
