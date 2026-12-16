"""Preparation of the folder of the smoke test (phase 2 of the closing, M13_M14_plan.md).

Usage (with bench-core, login node, no job; a few minutes):
    python scripts/smoke_seed.py            # creates $WMB/smoke/artifacts (stops if it exists)

It writes **only** under ``$WMB/smoke`` (``WMB_WRITE_ROOT``; each copy checks the destination) and
reads the real artifacts without changing them. No **test** data enter the smoke test (condition
of the user of 30 October 2026 for the fake freeze of SWEET):

- L1 and L2: per dataset and language two **development** problems, one stays ``dev`` and the
  other is relabelled ``test`` (in L2 preferably a program with at least 2 functions, for T2.4k),
  with their native negatives; three integration negatives per split (the test ones taken from
  development);
- L3 (only test in the benchmark): problems built from sources outside the test: an **excluded**
  ClassEval class (MCGMark oracle, D21), a CodeSearchNet **validation** function per language, a
  C++ function of the ``dev`` bucket of The Stack; the negatives are their canonical solutions;
- identical copies (same sha256) of: EvalPlus ground truth, attack pools, PromptMark frequency
  lists, freezes and L1+L2 thresholds of the frozen methods;
- **fake freeze of SWEET**: final selection and thresholds on L1+L2 of M9 copied, record
  ``freeze/sweet.json`` written only in the smoke test (D31 extension not included).

The baselines are not copied: the ``base/*`` steps of the chains generate them in the smoke test.

Attributes:
    MODELS: Models of the benchmark.
    FROZEN: Methods already frozen in the real store.
    ALL_LANGS: Languages of the benchmark.
    SWEET_LANGS: Languages of SWEET, as strings.
"""

from __future__ import annotations

import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bench.attacks.t2.truncate_k import MIN_FUNCTIONS
from bench.config.builder import load_experiment
from bench.data.l3_prompts import brace_prompt, cpp_prompts, python_prompt
from bench.data.loaders.base import normalize_newlines, read_parquet
from bench.data.loaders.classeval import ClassEvalLoader, classeval_key
from bench.data.loaders.codesearchnet import COLUMNS, csn_key, human_negative, problem_of
from bench.data.sources import STACK_COLUMNS, TheStackCppSource
from bench.domain.enums import Language, Level, Split
from bench.domain.models import CodeSample, Problem, SelectedConfig
from bench.hpo.freeze import (
    FINAL_LEVELS,
    FreezeRecord,
    FrozenCell,
    data_sha256,
    freeze_ref,
    load_freeze,
)
from bench.lang.functions import outermost_functions
from bench.lang.parsers import default_parsers
from bench.pipeline.stages.attack_pools import attack_pool_ref
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.evalplus_groundtruth import groundtruth_ref
from bench.pipeline.stages.prepare_data import (
    integration_ref,
    native_ref,
    pooled_integration_ref,
    problems_ref,
)
from bench.pipeline.stages.promptmark_freq import promptmark_freq_ref
from bench.pipeline.stages.tune import selected_ref
from bench.store.artifact_store import WRITE_ROOT_ENV, ArtifactStore
from bench.store.refs import ArtifactRef

MODELS = ("qwen25_coder_7b", "deepseek_coder_6p7b")
FROZEN = ("stone", "mcgmark", "acw", "promptmark")
ALL_LANGS = [Language.PYTHON, Language.JAVA, Language.CPP, Language.JAVASCRIPT]
SWEET_LANGS = [str(x) for x in ALL_LANGS]


class Seeder:
    """Copies and reduces the real artifacts into the smoke store.

    Attributes:
        real: Store of the real artifacts (read only).
        smoke: Store of the smoke test.
        root: Folder outside which nothing is written.
        parsers: Parser service.
        log: Lines of the final report.
    """

    def __init__(self, real: ArtifactStore, smoke: ArtifactStore, root: Path) -> None:
        """Initializes the seeder.

        Args:
            real: Store of the real artifacts.
            smoke: Store of the smoke test.
            root: Folder outside which nothing is written.
        """
        self.real, self.smoke, self.root = real, smoke, root.resolve()
        self.parsers = default_parsers()
        self.log: list[str] = []

    def _guard(self, path: Path) -> None:
        """Stops the program if a path is outside the root.

        Args:
            path: Destination to check.

        Raises:
            SystemExit: If the path is outside ``root``.
        """
        if not path.resolve().is_relative_to(self.root):
            raise SystemExit(f"refusing to write {path}: outside {self.root}")

    def copy(self, ref: ArtifactRef) -> bool:
        """Copies data and manifest of an artifact unchanged (same sha256).

        Args:
            ref: Reference of the artifact.

        Returns:
            True if copied, False if missing in the real store.
        """
        if not self.real.exists(ref):
            self.log.append(f"missing in the real store: {ref.path}")
            return False
        for src, dst in (
            (self.real.path_of(ref), self.smoke.path_of(ref)),
            (self.real.manifest_of(ref), self.smoke.manifest_of(ref)),
        ):
            self._guard(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        self.log.append(f"copied {ref.path}")
        return True

    def write(self, ref: ArtifactRef, table: pd.DataFrame, origin: ArtifactRef | None) -> None:
        """Writes a reduced table with the manifest of the original (``extra.smoke_seed``).

        Args:
            ref: Reference of the table in the smoke store.
            table: Reduced table.
            origin: Real artifact whose manifest is reused, or ``None`` for that of the L1
                Python problems.
        """
        self._guard(self.smoke.path_of(ref))
        manifest = self.real.read_manifest(origin) if origin is not None else None
        if manifest is None:
            manifest = self.real.read_manifest(problems_ref(Language.PYTHON))
        assert manifest is not None
        extra = {**(manifest.extra or {}), "smoke_seed": True}
        manifest = manifest.model_copy(
            update={
                "extra": extra,
                "n_rows_out": len(table),
                "n_rows_expected": None,
                "finished_at": None,
            }
        )
        self.smoke.write_table(ref, table.reset_index(drop=True), manifest)
        self.log.append(f"wrote {ref.path} ({len(table)} rows)")

    def level(self, level: str, lang: Language) -> None:
        """Writes the reduced problems, native negatives and integration negatives of a level.

        In L2 the programs with at least ``MIN_FUNCTIONS`` functions come first (for T2.4k). The
        L1 test integration negatives are taken from development.

        Args:
            level: ``L1`` or ``L2``.
            lang: Language.
        """
        ref = problems_ref(lang, level)
        problems = self.real.read_table(ref)
        dev = problems[problems["split"] == "dev"].sort_values("problem_key")
        chosen: dict[str, str] = {}
        for _, group in dev.groupby("dataset"):
            keys = list(group["problem_key"])
            if level == "L2":
                multi = [
                    k
                    for k, code in zip(
                        group["problem_key"], group["canonical_solution"], strict=True
                    )
                    if self.functions(str(code), lang) >= MIN_FUNCTIONS
                ]
                keys = [*multi, *[k for k in keys if k not in multi]]
            chosen[keys[0]] = "dev"
            if len(keys) > 1:
                chosen[keys[1]] = "test"
        picked = problems[problems["problem_key"].isin(chosen)].copy()
        picked["split"] = picked["problem_key"].map(chosen)
        self.write(ref, picked, ref)
        nat = native_ref(lang, level)
        natives = self.real.read_table(nat)
        natives = natives[natives["problem_key"].isin(chosen)].copy()
        natives["split"] = natives["problem_key"].map(chosen)
        self.write(nat, natives, nat)
        if level == "L1":
            for part in ("dev", "test"):
                iref = integration_ref(lang, part)
                if self.real.exists(integration_ref(lang, "dev")) and (
                    part == "dev" or self.real.exists(iref)
                ):
                    rows = self.real.read_table(integration_ref(lang, "dev")).head(3).copy()
                    rows["split"] = part
                    self.write(iref, rows, integration_ref(lang, "dev"))
        else:
            pref = pooled_integration_ref(lang)
            if self.real.exists(pref):
                self.write(pref, self.real.read_table(pref).head(3), pref)

    def functions(self, code: str, lang: Language) -> int:
        """Counts the outermost functions of a code.

        Args:
            code: Source code.
            lang: Language.

        Returns:
            The number of functions.
        """
        return len(outermost_functions(self.parsers.parse(code, lang).root_node, lang))

    def level3(self, cfg: Any) -> None:
        """Builds the L3 problems from sources outside the test; writes them with their negatives.

        The ClassEval class is the first excluded one (oracle class, outside the benchmark).

        Args:
            cfg: Configuration of the experiment.
        """
        problems: dict[Language, list[Problem]] = {lang: [] for lang in ALL_LANGS}
        loader = ClassEvalLoader(cfg.datasets["classeval"])
        excluded = sorted(loader.excluded)[0]
        row = next(r for r in loader.all_rows if classeval_key(r["task_id"]) == excluded)
        problems[Language.PYTHON].append(
            Problem(
                problem_key=excluded,
                dataset="classeval",
                level=Level.L3,
                language=Language.PYTHON,
                split=Split.TEST,
                prompt_text=normalize_newlines(row["skeleton"]),
                entry_point=row["class_name"],
                canonical_solution=normalize_newlines(row["solution_code"]),
                test_ref=row["task_id"],
                contamination_risk=False,
                loc_to_generate=1,
            )
        )
        csn = cfg.datasets["codesearchnet"]
        for lang in (Language.PYTHON, Language.JAVA, Language.JAVASCRIPT):
            frame = read_parquet(csn.file(f"{lang}/validation"), COLUMNS)
            for r in frame.head(200).itertuples(index=False):
                code = normalize_newlines(str(r.whole_func_string))
                doc = str(r.func_documentation_string or "")
                if not doc.strip():
                    continue
                fn = (
                    python_prompt(code, self.parsers)
                    if lang is Language.PYTHON
                    else brace_prompt(code, lang, doc, self.parsers)
                )
                if not isinstance(fn, str):
                    problems[lang].append(
                        problem_of(csn_key(lang, str(r.func_code_url)), lang, fn).model_copy(
                            update={"split": Split.TEST}
                        )
                    )
                    break
        stack = TheStackCppSource(
            cfg.datasets["thestack_cpp"],
            cfg.negatives.thestack_partition,
            cfg.global_seed,
            self.parsers,
        )
        import pyarrow.parquet as pq

        table = pq.read_table(
            stack.spec.file(sorted(stack.spec.files)[0]), columns=list(STACK_COLUMNS)
        )
        for row in table.to_pylist():
            if stack.bucket(str(row["max_stars_repo_name"] or row["hexsha"])) != "dev":
                continue
            found, _ = cpp_prompts(normalize_newlines(str(row["content"] or "")), self.parsers)
            if found:
                pf = found[0]
                problems[Language.CPP].append(
                    Problem(
                        problem_key=f"thestack/{row['hexsha']}:{pf.start_line}",
                        dataset="thestack_cpp",
                        level=Level.L3,
                        language=Language.CPP,
                        split=Split.TEST,
                        prompt_text=pf.prompt,
                        entry_point=pf.entry_point,
                        canonical_solution=pf.code,
                        test_ref=None,
                        contamination_risk=True,
                        loc_to_generate=pf.loc_to_generate,
                    )
                )
                break
        for lang, items in problems.items():
            origin = problems_ref(lang, "L3")
            self.write(origin, pd.DataFrame([p.model_dump(mode="json") for p in items]), origin)
            natives = [
                (human_negative(_cand(p), lang, p.dataset)).model_copy(update={"split": Split.TEST})
                for p in items
            ]
            df = pd.DataFrame(
                [s.model_dump(mode="json") for s in natives], columns=list(CodeSample.model_fields)
            )
            self.write(native_ref(lang, "L3"), df, native_ref(lang, "L3"))

    def references(self) -> None:
        """Copies the reference artifacts and the freezes and L1+L2 thresholds of frozen methods."""
        self.copy(groundtruth_ref())
        self.copy(promptmark_freq_ref("python"))
        for lang in ALL_LANGS:
            self.copy(attack_pool_ref(str(lang)))
        for method in FROZEN:
            record = load_freeze(self.real, method)
            if record is None:
                self.log.append(f"{method} not frozen in the real store")
                continue
            self.copy(freeze_ref(method))
            for cell in record.cells:
                if cell.config_hash:
                    self.copy(
                        threshold_ref(
                            method, cell.model_id, cell.language, cell.config_hash, FINAL_LEVELS
                        )
                    )

    def fake_sweet_freeze(self) -> None:
        """Copies the M9 selections and thresholds of SWEET and writes a fake freeze record."""
        cells = []
        for model in MODELS:
            for lang in SWEET_LANGS:
                sel_ref = selected_ref("sweet", model, lang, FINAL_LEVELS)
                if not self.copy(sel_ref):
                    continue
                selected = self.smoke.read_model(sel_ref, SelectedConfig)
                thr = threshold_ref("sweet", model, lang, str(selected.config_hash), FINAL_LEVELS)
                if not self.copy(thr):
                    continue
                cells.append(
                    FrozenCell(
                        model_id=model,
                        language=lang,
                        config_hash=selected.config_hash,
                        hparams=dict(selected.hparams),
                        selected_sha256=data_sha256(self.smoke, sel_ref),
                        threshold_sha256=data_sha256(self.smoke, thr),
                        constraint_satisfied=selected.constraint_satisfied,
                    )
                )
        record = FreezeRecord(
            method="sweet",
            frozen_at=datetime.now(UTC),
            levels=list(FINAL_LEVELS),
            grid_sha256=None,
            candidate_hashes=[],
            cells=cells,
        )
        ref = freeze_ref("sweet")
        self._guard(self.smoke.path_of(ref))
        manifest = self.real.read_manifest(freeze_ref("stone"))
        assert manifest is not None
        self.smoke.write_model(
            ref,
            record,
            manifest.model_copy(
                update={"extra": {"smoke_seed": True, "fake_freeze": True}, "finished_at": None}
            ),
        )
        self.log.append(f"wrote the FAKE freeze of sweet ({len(cells)} cells), smoke test only")


def _cand(p: Problem) -> Any:
    """Wraps the canonical solution of a problem in a ``Candidate``.

    Args:
        p: Problem.

    Returns:
        The candidate.
    """
    from bench.data.sources import Candidate

    return Candidate(p.problem_key, p.canonical_solution or "", 1, "")


def main() -> int:
    """Seeds the smoke folder and prints the log.

    Returns:
        0 on success, 1 if the smoke folder already exists.
    """
    cfg = load_experiment(["paths=cluster", "stage=selftest"])
    root = Path(cfg.paths.wmb) / "smoke"
    artifacts = root / "artifacts"
    if artifacts.exists():
        sys.stdout.write(f"{artifacts} exists: the smoke test is already seeded\n")
        return 1
    os.environ[WRITE_ROOT_ENV] = str(root)
    seeder = Seeder(ArtifactStore(Path(cfg.paths.artifacts)), ArtifactStore(artifacts), root)
    for level in ("L1", "L2"):
        for lang in ALL_LANGS:
            seeder.level(level, lang)
    seeder.level3(cfg)
    seeder.references()
    seeder.fake_sweet_freeze()
    sys.stdout.write("\n".join(seeder.log) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
