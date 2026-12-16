"""Stage ``prepare_data`` for the Levels 1, 2 and 3 (SPEC §10, §15.2; ADR-004, ADR-011).

One cell per level. Level 1, under ``data/``:

- ``splits/split.parquet``: split (dev/test) of each L1 ``problem_key`` (I4, D7);
- ``problems/L1_<lang>.parquet``: problems with prompt;
- ``negatives/L1_<lang>_native.parquet``: native human negatives (canonical/original
  solutions);
- ``negatives/L1_<lang>_integration_<dev|test>.parquet``: integration from CodeSearchNet or
  The Stack, stratified by deciles of lines.

Level 2 (CodeNet, selection of ``codenet_selected.yaml``):

- ``splits/split_L2.parquet``, ``problems/L2_<lang>.parquet``,
  ``negatives/L2_<lang>_native.parquet`` (5 accepted submissions per problem);
- ``negatives/L1L2_<lang>_integration_dev.parquet``: integration of the development negatives
  resampled on the **combined** distribution of the L1+L2 development natives (item 3 of the
  project TODO list, option 2 of the rule of the user of 13 October 2026:
  ``M9_negatives_compare.txt``). The lines are those of SPEC §10.3 (``count_code_lines``),
  because ``function_loc`` does not apply to the complete CodeNet programs. It replaces the L1
  development integration when the calibration uses L1+L2; the L1 one stays for the
  provisional thresholds of M7 and M8.

Level 3: ``splits/split_L3.parquet``, ``problems/L3_<lang>.parquet`` and
``negatives/L3_<lang>_native.parquet`` (the natives all in the test split). The prompts are
sampled from CodeSearchNet (The Stack for C++) stratified by deciles of the body lines, plus
ClassEval for Python; the CodeSearchNet functions already used as L1 test integration
negatives are removed from prompts and negatives (D39).

Each manifest declares ``n_rows_expected`` from the configuration: the ``InvariantObserver``
thus enforces the counts of SPEC §10.2.

Attributes:
    logger: Logger of the module.
    HEP_LANGUAGES: Languages of HumanEvalPack used at L1.
    N_CODENET_NEGATIVES: Human negatives per problem and language (``codenet_selected.yaml``).
    POOLED_SEED_LABEL: Seed label of the combined L1+L2 integration.
    Part: Name of a split part.
    PARTS: Split of each part.
    CSN_SPLIT: CodeSearchNet split used for each part (SPEC §10.4).
"""

from __future__ import annotations

import logging
import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.data.loaders.base import human_sample
from bench.data.loaders.classeval import ClassEvalLoader
from bench.data.loaders.codenet import CodeNetLoader
from bench.data.loaders.codesearchnet import CodeSearchNetLoader, human_negative
from bench.data.loaders.humanevalpack import HumanEvalPackLoader
from bench.data.loaders.humanevalplus import HumanEvalPlusLoader
from bench.data.loaders.mbpp_original import MbppOriginalLoader
from bench.data.loaders.mbppplus import MbppPlusLoader
from bench.data.loaders.thestack_cpp import TheStackCppLoader
from bench.data.negatives import StratifiedSampler, code_fingerprint, deduplicate, ks_statistic
from bench.data.sources import Candidate, CodeSearchNetSource, TheStackCppSource
from bench.data.splitter import ProblemSplitter, apply_split, apply_split_samples, family_of
from bench.domain.enums import Language, Level, Split
from bench.domain.errors import ConfigError, DataError
from bench.domain.ids import derive_seed
from bench.domain.models import CodeSample, Problem
from bench.lang.functions import function_loc
from bench.lang.line_counter import count_code_lines
from bench.lang.parsers import default_parsers
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

HEP_LANGUAGES = (Language.JAVA, Language.CPP, Language.JAVASCRIPT)
N_CODENET_NEGATIVES = 5
POOLED_SEED_LABEL = "l1l2_dev_negatives"
Part = Literal["dev", "test"]
PARTS: dict[Part, Split] = {"dev": Split.DEV, "test": Split.TEST}
CSN_SPLIT: dict[Part, str] = {"dev": "validation", "test": "test"}


def split_ref(level: str = "L1") -> ArtifactRef:
    """Returns the reference of the dev/test split table of a level."""
    name = "split.parquet" if Level(level) is Level.L1 else f"split_{Level(level)}.parquet"
    return ArtifactRef.of("split", f"data/splits/{name}")


def problems_ref(lang: Language, level: str = "L1") -> ArtifactRef:
    """Returns the reference of the problems of a level and language."""
    return ArtifactRef.of("problems", f"data/problems/{Level(level)}_{Language(lang)}.parquet")


def native_ref(lang: Language, level: str = "L1") -> ArtifactRef:
    """Returns the reference of the native human negatives of a level and language."""
    path = f"data/negatives/{Level(level)}_{Language(lang)}_native.parquet"
    return ArtifactRef.of("negatives", path)


def pooled_integration_ref(lang: Language) -> ArtifactRef:
    """Returns the reference of the development integration on the combined L1+L2 distribution.

    Item 3 of the project TODO list.

    Args:
        lang: Language.

    Returns:
        The reference.
    """
    path = f"data/negatives/L1L2_{Language(lang)}_integration_dev.parquet"
    return ArtifactRef.of("negatives", path)


def integration_ref(lang: Language, part: str) -> ArtifactRef:
    """Returns the reference of the L1 integration negatives of a part (``dev`` or ``test``)."""
    return ArtifactRef.of(
        "negatives", f"data/negatives/L1_{Language(lang)}_integration_{part}.parquet"
    )


def _loc_stats(values: Sequence[int]) -> dict[str, float]:
    """Returns count, mean and population standard deviation of line counts."""
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 4) if values else 0.0,
        "pstdev": round(statistics.pstdev(values), 4) if values else 0.0,
    }


@STAGES.register("prepare_data")
class PrepareDataStage(Stage):
    """Problems, split and human negatives of a level (L1, L2 or L3).

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "prepare_data"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"split", "problems", "negatives"})
    cell_axes: ClassVar[tuple[str, ...]] = ("level",)

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._stack_pools: dict[str, list[Candidate]] | None = None
        self._stack_info: dict[str, Any] = {}

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage with the configuration."""
        return cls(config)

    def _cfg(self) -> ExperimentConfig:
        """Returns the configuration.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("prepare_data needs the experiment configuration")
        return self.config

    def _languages(self) -> list[Language]:
        """Returns the languages of the configuration.

        Raises:
            ConfigError: If the configuration has levels other than L1, L2 and L3.
        """
        cfg = self._cfg()
        supported = (Level.L1, Level.L2, Level.L3)
        unsupported = sorted(str(lv) for lv in cfg.levels if lv not in supported)
        if unsupported:
            raise ConfigError(
                f"prepare_data: levels {unsupported} are not available yet (L4 after L3, "
                "Milestone 13); run with levels among [L1, L2, L3]"
            )
        return [Language(lang) for lang in cfg.languages]

    @staticmethod
    def _level(cell: Cell) -> Level:
        """Returns the level of the cell (L1 if missing)."""
        return Level(cell.level or "L1")

    def _parts(self, lang: Language) -> list[Part]:
        """Returns the parts with an integration source for a language."""
        return sorted(self._cfg().negatives.sources.get(lang, {}))

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the inputs of the level.

        None for L1; for L3 the L1 test integration from CodeSearchNet (D39); for L2 the L1
        natives, because the combined reference of the new integration uses the L1 development
        natives.
        """
        if self._level(cell) is Level.L1:
            return []
        if self._level(cell) is Level.L3:
            sources = self._cfg().negatives.sources
            return [integration_ref(lang, "test") for lang in self._languages()
                    if sources.get(lang, {}).get("test") == "codesearchnet"]  # fmt: skip
        return [native_ref(lang) for lang in self._languages()]

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns split, problems and negatives of the level for each language."""
        langs = self._languages()
        if self._level(cell) is Level.L3:
            refs = [split_ref("L3")]
            for lang in langs:
                refs += [problems_ref(lang, "L3"), native_ref(lang, "L3")]
            return refs
        if self._level(cell) is Level.L2:
            refs = [split_ref("L2")]
            for lang in langs:
                refs += [problems_ref(lang, "L2"), native_ref(lang, "L2")]
                refs += [pooled_integration_ref(lang)] if "dev" in self._parts(lang) else []
            return refs
        refs = [split_ref()]
        for lang in langs:
            refs += [problems_ref(lang), native_ref(lang)]
            refs += [integration_ref(lang, part) for part in self._parts(lang)]
        return refs

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Prepares the data of the level of the cell.

        For L1 the Python problems are always loaded, because they define the families of the
        split.

        Args:
            cell: Cell.
            ctx: Stage context.

        Raises:
            DataError: If the HumanEvalPack IDs differ from the HumanEval+ IDs, or MBPP+ problems
                have no original MBPP solution.
        """
        if self._level(cell) is Level.L2:
            self._run_l2(ctx)
            return
        if self._level(cell) is Level.L3:
            self._run_l3(ctx)
            return
        cfg = self._cfg()
        langs = self._languages()
        ds = cfg.datasets
        parsers = default_parsers()
        he = HumanEvalPlusLoader(ds["humanevalplus"], parsers)
        mbpp_plus = MbppPlusLoader(ds["mbppplus"], parsers)
        mbpp_orig = MbppOriginalLoader(ds["mbpp_original"], parsers)
        hep = HumanEvalPackLoader(ds["humanevalpack"], parsers)

        problems: dict[Language, list[Problem]] = {
            Language.PYTHON: he.load_problems(Language.PYTHON)
            + mbpp_plus.load_problems(Language.PYTHON)
        }
        he_keys = {
            p.problem_key
            for p in problems[Language.PYTHON]
            if family_of(p.problem_key) == "humaneval"
        }
        if hep.python_keys() != he_keys:
            raise DataError("HumanEvalPack python IDs differ from HumanEval+ IDs")
        for lang in HEP_LANGUAGES:
            if lang in langs:
                problems[lang] = hep.load_problems(lang)
                if {p.problem_key for p in problems[lang]} != he_keys:
                    raise DataError(f"HumanEvalPack {lang} IDs differ from HumanEval+ IDs")

        splitter = ProblemSplitter(cfg.split, cfg.global_seed)
        split = splitter.assign([p for plist in problems.values() for p in plist])

        natives: dict[Language, list[CodeSample]] = {
            Language.PYTHON: he.load_human_negatives(Language.PYTHON)
            + mbpp_orig.load_human_negatives(Language.PYTHON)
        }
        mbpp_keys = {
            s.problem_key for s in natives[Language.PYTHON] if family_of(s.problem_key) == "mbpp"
        }
        missing = sorted({k for k in split if family_of(k) == "mbpp"} - mbpp_keys)
        if missing:
            raise DataError(f"MBPP+ problems without an original MBPP solution: {missing[:5]}")
        extra = splitter.assign_extra(mbpp_keys, split)
        full_split = {**split, **extra}
        for lang in HEP_LANGUAGES:
            if lang in langs:
                natives[lang] = hep.load_human_negatives(lang)

        self._write_split(ctx, splitter, split, full_split)
        for lang in langs:
            self._write_problems(ctx, lang, apply_split(problems[lang], split))
            assigned = apply_split_samples(natives[lang], full_split)
            native_locs = self._write_natives(ctx, lang, assigned)
            for part in self._parts(lang):
                self._write_integration(ctx, lang, part, assigned, native_locs)

    def _expected_split_rows(self) -> int:
        """Returns the expected rows of the L1 split table (HumanEval plus original MBPP).

        Raises:
            ConfigError: If ``expected_rows.all`` of ``mbpp_original`` is missing.
        """
        cfg = self._cfg()
        orig = cfg.datasets["mbpp_original"].expected_rows.get("all")
        if orig is None:
            raise ConfigError("dataset mbpp_original: expected_rows.all is required")
        return cfg.split.families["humaneval"].total + orig

    def _write_split(
        self,
        ctx: StageContext,
        splitter: ProblemSplitter,
        prompt_split: dict[str, Split],
        full_split: dict[str, Split],
    ) -> None:
        """Writes the L1 split table, with prompt and negative-only problems.

        Args:
            ctx: Stage context.
            splitter: Problem splitter.
            prompt_split: Split of the prompt problems.
            full_split: Split of all the problems, negative-only included.
        """
        rows = [
            {
                "problem_key": key,
                "family": family_of(key),
                "split": str(part),
                "role": "prompt" if key in prompt_split else "negative_only",
                "split_seed": splitter.rank(key)[0],
            }
            for key, part in sorted(full_split.items())
        ]
        df = pd.DataFrame(rows)
        counts = Counter(f"{r['family']}/{r['role']}/{r['split']}" for r in rows)
        extra = {"counts": dict(sorted(counts.items()))}
        ref = split_ref()
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref,
                n_rows_in=len(full_split),
                n_rows_out=len(df),
                n_rows_expected=self._expected_split_rows(),
                extra=extra,
            ),
        )

    def _expected_problems(self, lang: Language, level: Level = Level.L1) -> int:
        """Returns the expected problems of a language and level.

        L3: CodeSearchNet or The Stack, plus ClassEval for Python only.
        """
        fams = self._cfg().split.families
        if level is Level.L2:
            return fams["codenet"].total
        if level is Level.L3:
            family = "thestack" if lang is Language.CPP else "csn"
            return fams[family].total + (fams["classeval"].total if lang is Language.PYTHON else 0)
        if lang is Language.PYTHON:
            return fams["humaneval"].total + fams["mbpp"].total
        return fams["humaneval"].total

    def _write_problems(
        self,
        ctx: StageContext,
        lang: Language,
        problems: list[Problem],
        level: Level = Level.L1,
        extra_info: dict[str, Any] | None = None,
    ) -> None:
        """Writes the problems of a language and level with their manifest.

        Args:
            ctx: Stage context.
            lang: Language.
            problems: Problems.
            level: Level.
            extra_info: Extra manifest fields, if any.
        """
        df = pd.DataFrame([p.model_dump(mode="json") for p in problems])
        stats = {
            name: _loc_stats([int(x) for x in group["loc_to_generate"]])
            for name, group in df.groupby("dataset")
        }
        extra = {
            "loc_to_generate": stats,
            "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
            **(extra_info or {}),
        }
        ref = problems_ref(lang, str(level))
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref,
                n_rows_in=len(problems),
                n_rows_out=len(df),
                n_rows_expected=self._expected_problems(lang, level),
                extra=extra,
            ),
        )

    def _expected_natives(self, lang: Language, level: Level = Level.L1) -> int:
        """Returns the expected native negatives of a language and level (L1 or L2).

        Raises:
            ConfigError: If the expected rows of the source datasets are missing.
        """
        ds = self._cfg().datasets
        if level is Level.L2:
            return self._cfg().split.families["codenet"].total * N_CODENET_NEGATIVES
        if lang is Language.PYTHON:
            he_rows = ds["humanevalplus"].expected_rows.get("data")
            orig_rows = ds["mbpp_original"].expected_rows.get("all")
            if he_rows is None or orig_rows is None:
                raise ConfigError("expected_rows of humanevalplus/mbpp_original are required")
            return he_rows + orig_rows
        role = {Language.JAVA: "java", Language.CPP: "cpp", Language.JAVASCRIPT: "js"}[lang]
        rows = ds["humanevalpack"].expected_rows.get(role)
        if rows is None:
            raise ConfigError(f"expected_rows.{role} of humanevalpack is required")
        return rows

    def _write_natives(
        self,
        ctx: StageContext,
        lang: Language,
        samples: list[CodeSample],
        level: Level = Level.L1,
        expected: int | None = None,
    ) -> dict[str, int]:
        """Writes the native negatives of a language and level with their manifest.

        Outside L1 the lines of SPEC §10.3 are added too (complete programs).

        Args:
            ctx: Stage context.
            lang: Language.
            samples: Native negatives.
            level: Level.
            expected: Expected rows; ``None`` computes them from the configuration.

        Returns:
            The function lines by sample id.
        """
        parsers = default_parsers()
        locs = {s.sample_id: function_loc(s.code, lang, parsers) for s in samples}
        df = pd.DataFrame([s.model_dump(mode="json") for s in samples])
        df["loc"] = [locs[s.sample_id] for s in samples]
        if level is not Level.L1:
            df["code_lines"] = [count_code_lines(s.code, lang, parsers=parsers) for s in samples]
        counts = Counter(f"{s.dataset}/{s.split}" for s in samples)
        extra = {"split_counts": dict(sorted(counts.items()))}
        ref = native_ref(lang, str(level))
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref,
                n_rows_in=len(samples),
                n_rows_out=len(df),
                n_rows_expected=self._expected_natives(lang, level)
                if expected is None
                else expected,
                extra=extra,
            ),
        )
        return locs

    def _target(self, lang: Language, part: Part, natives: list[CodeSample]) -> int:
        """Returns the integration negatives needed to reach the total of a part."""
        neg = self._cfg().negatives
        own = sum(1 for s in natives if s.split is PARTS[part])
        total = neg.min_dev_negatives if part == "dev" else neg.l1_test_total
        return max(0, total - own)

    def _candidates(
        self, lang: Language, part: Part
    ) -> tuple[list[Candidate], dict[str, Any], str]:
        """Returns the integration candidates of a language and part.

        CodeSearchNet: the candidates of the split of the part, without repositories of the
        other part. The Stack (C++ only): the bucket of the part, read in a single pass over the
        files for dev and test.

        Args:
            lang: Language.
            part: Part.

        Returns:
            The candidates, the statistics for the manifest and the source name.

        Raises:
            ConfigError: If The Stack is used for a language other than C++, or the source is
                unknown.
        """
        cfg = self._cfg()
        source = cfg.negatives.sources[lang][part]
        if source == "codesearchnet":
            csn = CodeSearchNetSource(cfg.datasets["codesearchnet"])
            own_split = CSN_SPLIT[part]
            other_split = CSN_SPLIT["test" if part == "dev" else "dev"]
            cands, stats = csn.candidates(lang, own_split)
            other = csn.repos(lang, other_split)
            kept = [c for c in cands if c.repo not in other]
            info = stats.as_dict() | {
                "csn_split": own_split,
                "dropped_repo_overlap": len(cands) - len(kept),
            }
            return kept, info, source
        if source == "thestack_cpp":
            if lang is not Language.CPP:
                raise ConfigError(f"thestack_cpp provides only C++ negatives, not {lang}")
            bucket = "l1_test" if part == "test" else "dev"
            if self._stack_pools is None:
                stack = TheStackCppSource(
                    cfg.datasets["thestack_cpp"], cfg.negatives.thestack_partition, cfg.global_seed
                )
                buckets = ["l1_test" if p == "test" else "dev" for p in self._parts(lang)]
                self._stack_pools, stats = stack.candidates(buckets)
                self._stack_info = stats.as_dict()
            return self._stack_pools[bucket], self._stack_info | {"thestack_bucket": bucket}, source
        raise ConfigError(f"unknown negatives source '{source}' for {lang}/{part}")

    def _write_integration(
        self,
        ctx: StageContext,
        lang: Language,
        part: Part,
        natives: list[CodeSample],
        native_locs: dict[str, int],
    ) -> None:
        """Writes the L1 integration negatives of a part, stratified on the native lines.

        Args:
            ctx: Stage context.
            lang: Language.
            part: Part.
            natives: Native negatives with their split.
            native_locs: Function lines by sample id.
        """
        cfg = self._cfg()
        n = self._target(lang, part, natives)
        reference = [native_locs[s.sample_id] for s in natives if s.split is PARTS[part]]
        candidates, info, source = self._candidates(lang, part)
        fingerprints = [code_fingerprint(s.code) for s in natives]
        candidates, dropped_dup = deduplicate(candidates, fingerprints)
        seed = derive_seed(cfg.global_seed, "sample", source, str(lang), f"l1_{part}_negatives")
        result = StratifiedSampler(cfg.negatives.n_bins).sample(reference, candidates, n, seed)

        samples = [
            human_sample(
                problem_key=c.key,
                dataset=source,
                language=lang,
                level=Level.L1,
                code=c.code,
                contamination_risk=True,
            ).model_copy(update={"split": PARTS[part]})
            for c in result.selected
        ]
        columns = [*CodeSample.model_fields, "loc", "repo"]
        rows = [
            s.model_dump(mode="json") | {"loc": c.loc, "repo": c.repo}
            for s, c in zip(samples, result.selected, strict=True)
        ]
        df = pd.DataFrame(rows, columns=columns)
        extra = {
            "source": source,
            "seed": seed,
            "reference": _loc_stats(reference),
            "selected_loc": _loc_stats([c.loc for c in result.selected]),
            "dropped_duplicates": dropped_dup,
            "candidates_after_filters": len(candidates),
            **info,
            **result.as_dict(),
        }
        if result.moved:
            logger.warning(
                "%s/%s: %d samples moved between adjacent bins", lang, part, result.moved
            )
        ref = integration_ref(lang, part)
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref, n_rows_in=len(candidates), n_rows_out=len(df), n_rows_expected=n, extra=extra
            ),
        )

    def _l1_test_integration_keys(self, ctx: StageContext, lang: Language) -> set[str]:
        """Returns the CodeSearchNet test functions already used as L1 test integration (D39).

        Args:
            ctx: Stage context.
            lang: Language.

        Returns:
            Their keys; empty if the L1 test source is not CodeSearchNet.
        """
        if self._cfg().negatives.sources.get(lang, {}).get("test") != "codesearchnet":
            return set()
        table = ctx.store.read_table(integration_ref(lang, "test"))
        return {str(k) for k in table["problem_key"]}

    def _sample_prompts(
        self, pool: list[Problem], dataset: str, lang: Language
    ) -> tuple[list[Problem], dict[str, Any]]:
        """Samples ``l3_prompts`` prompts stratified by deciles of the body lines of the pool.

        Args:
            pool: Prompt pool.
            dataset: Dataset name, for the seed.
            lang: Language.

        Returns:
            The chosen problems and the statistics for the manifest.
        """
        cfg = self._cfg()
        n = cfg.negatives.l3_prompts
        by_key = {p.problem_key: p for p in pool}
        cands = [
            Candidate(p.problem_key, p.canonical_solution or "", int(p.loc_to_generate or 0), "")
            for p in pool
        ]
        seed = derive_seed(cfg.global_seed, "sample", dataset, str(lang), "l3_prompts")
        reference = [c.loc for c in cands]
        result = StratifiedSampler(cfg.negatives.n_bins).sample(reference, cands, n, seed)
        info = {
            "seed": seed,
            "pool": _loc_stats(reference),
            "selected_loc": _loc_stats([c.loc for c in result.selected]),
            **result.as_dict(),
        }
        return [by_key[c.key] for c in result.selected], info

    def _run_l3(self, ctx: StageContext) -> None:
        """Prepares the data of Level 3.

        The ``d39_*`` statistics count the functions already used as L1 test integration
        negatives, removed from prompts and negatives. The split families count the problems of
        one language (500 per language).

        Args:
            ctx: Stage context.
        """
        cfg = self._cfg()
        langs = self._languages()
        parsers = default_parsers()
        splitter = ProblemSplitter(cfg.split, cfg.global_seed)
        problems: dict[Language, list[Problem]] = {}
        natives: dict[Language, list[CodeSample]] = {}
        info: dict[Language, dict[str, Any]] = {}
        for lang in langs:
            problems[lang], natives[lang], info[lang] = [], [], {}
            if lang is Language.PYTHON:
                classeval = ClassEvalLoader(cfg.datasets["classeval"], parsers)
                problems[lang] += classeval.load_problems(lang)
                natives[lang] += classeval.load_human_negatives(lang)
            if lang is Language.CPP:
                stack = TheStackCppLoader(
                    cfg.datasets["thestack_cpp"], cfg.negatives.thestack_partition,
                    cfg.global_seed, parsers,
                )  # fmt: skip
                pool, negatives, pool_info = stack.pools
                chosen, sample_info = self._sample_prompts(pool, "thestack_cpp", lang)
                problems[lang] += chosen
                natives[lang] += self._stack_negatives(chosen, negatives, lang)
                info[lang]["thestack_cpp"] = pool_info | {"prompt_sampling": sample_info}
                continue
            csn = CodeSearchNetLoader(cfg.datasets["codesearchnet"], parsers)
            excluded = self._l1_test_integration_keys(ctx, lang)
            pool, funnel = csn.prompt_pool(lang)
            negatives, neg_stats = csn.negative_pool(lang)
            kept_pool = [p for p in pool if p.problem_key not in excluded]
            kept_neg = [c for c in negatives if c.key not in excluded]
            chosen, sample_info = self._sample_prompts(kept_pool, "codesearchnet", lang)
            problems[lang] += chosen
            natives[lang] += [human_negative(c, lang, "codesearchnet") for c in kept_neg]
            info[lang]["codesearchnet"] = {
                "prompt_funnel": funnel,
                "negative_source": neg_stats,
                "d39_l1_integration_test": len(excluded),
                "d39_excluded_from_prompt_pool": len(pool) - len(kept_pool),
                "d39_excluded_from_negatives": len(negatives) - len(kept_neg),
                "prompt_sampling": sample_info,
            }
        split: dict[str, Split] = {}
        for lang in langs:
            split |= splitter.assign(problems[lang])
        self._write_split_l3(ctx, splitter, split)
        for lang in langs:
            self._write_problems(
                ctx, lang, apply_split(problems[lang], split), Level.L3, {"sources": info[lang]}
            )
            assigned = [s.model_copy(update={"split": Split.TEST}) for s in natives[lang]]
            self._write_natives(ctx, lang, assigned, Level.L3, expected=len(assigned))

    def _stack_negatives(
        self, chosen: list[Problem], negatives: list[Candidate], lang: Language
    ) -> list[CodeSample]:
        """Returns the C++ negatives of L3.

        They are the functions of the prompts plus the others up to ``l3_thestack_negatives``,
        stratified by deciles of the lines of all the functions of the bucket.

        Args:
            chosen: Chosen prompts.
            negatives: Functions of the bucket.
            lang: Language.

        Returns:
            The negatives, sorted by key.

        Raises:
            DataError: If a prompt has no negative.
        """
        cfg = self._cfg()
        chosen_keys = {p.problem_key for p in chosen}
        own = [c for c in negatives if c.key in chosen_keys]
        if len(own) != len(chosen_keys):
            raise DataError(f"thestack_cpp: {len(chosen_keys) - len(own)} prompts without negative")
        rest = [c for c in negatives if c.key not in chosen_keys]
        n = cfg.negatives.l3_thestack_negatives - len(own)
        seed = derive_seed(cfg.global_seed, "sample", "thestack_cpp", str(lang), "l3_negatives")
        reference = [c.loc for c in negatives]
        result = StratifiedSampler(cfg.negatives.n_bins).sample(reference, rest, n, seed)
        kept = sorted(own + result.selected, key=lambda c: c.key)
        return [human_negative(c, lang, "thestack_cpp") for c in kept]

    def _write_split_l3(
        self, ctx: StageContext, splitter: ProblemSplitter, split: dict[str, Split]
    ) -> None:
        """Writes the L3 split table.

        Args:
            ctx: Stage context.
            splitter: Problem splitter.
            split: Split of the problems.
        """
        rows = [
            {
                "problem_key": key,
                "family": family_of(key),
                "split": str(part),
                "role": "prompt",
                "split_seed": splitter.rank(key)[0],
            }
            for key, part in sorted(split.items())
        ]
        df = pd.DataFrame(rows)
        counts = Counter(f"{r['family']}/{r['split']}" for r in rows)
        ref = split_ref("L3")
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref,
                n_rows_in=len(split),
                n_rows_out=len(df),
                n_rows_expected=sum(
                    self._expected_problems(lang, Level.L3) for lang in self._languages()
                ),  # fmt: skip
                extra={"counts": dict(sorted(counts.items()))},
            ),
        )

    def _run_l2(self, ctx: StageContext) -> None:
        """Prepares the data of Level 2 and the combined L1+L2 integration.

        Args:
            ctx: Stage context.
        """
        cfg = self._cfg()
        langs = self._languages()
        loader = CodeNetLoader(cfg.datasets["codenet"], default_parsers())
        problems = {lang: loader.load_problems(lang) for lang in langs}
        splitter = ProblemSplitter(cfg.split, cfg.global_seed)
        split = splitter.assign([p for plist in problems.values() for p in plist])
        funnel = loader.funnel()
        self._write_split_l2(ctx, splitter, split, funnel)
        for lang in langs:
            self._write_problems(
                ctx, lang, apply_split(problems[lang], split), Level.L2, {"selection": funnel}
            )
            natives = apply_split_samples(loader.load_human_negatives(lang), split)
            self._write_natives(ctx, lang, natives, Level.L2)
            if "dev" in self._parts(lang):
                self._write_pooled_integration(ctx, lang, natives)

    def _write_split_l2(
        self,
        ctx: StageContext,
        splitter: ProblemSplitter,
        split: dict[str, Split],
        funnel: list[dict[str, Any]],
    ) -> None:
        """Writes the L2 split table, with the filter-by-filter count of the selection.

        The count was asked by the user on 13 October 2026.

        Args:
            ctx: Stage context.
            splitter: Problem splitter.
            split: Split of the problems.
            funnel: Count of each selection filter.
        """
        rows = [
            {
                "problem_key": key,
                "family": family_of(key),
                "split": str(part),
                "role": "prompt",
                "split_seed": splitter.rank(key)[0],
            }
            for key, part in sorted(split.items())
        ]
        df = pd.DataFrame(rows)
        counts = Counter(f"{r['family']}/{r['split']}" for r in rows)
        extra = {"counts": dict(sorted(counts.items())), "selection": funnel}
        ref = split_ref("L2")
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref,
                n_rows_in=len(split),
                n_rows_out=len(df),
                n_rows_expected=self._cfg().split.families["codenet"].total,
                extra=extra,
            ),
        )

    def _write_pooled_integration(
        self, ctx: StageContext, lang: Language, l2_natives: list[CodeSample]
    ) -> None:
        """Writes the development integration on the combined L1+L2 native distribution.

        Item 3 of the project TODO list. Same procedure as ADR-004 (same candidates, filters,
        deduplication, stratification by deciles) with three differences: the reference is the
        development natives of L1 **and** of L2; the lines are those of SPEC §10.3
        (``count_code_lines``); the total of ``min_dev_negatives`` also includes the L2 natives.

        Args:
            ctx: Stage context.
            lang: Language.
            l2_natives: L2 native negatives with their split.
        """
        cfg = self._cfg()
        parsers = default_parsers()

        def lines(code: str) -> int:
            """Returns the code lines of SPEC §10.3."""
            return count_code_lines(code, lang, parsers=parsers)

        l1_table = ctx.store.read_table(native_ref(lang))
        l1_codes = [str(c) for c in l1_table["code"]]
        l1_dev = [str(c) for c in l1_table.loc[l1_table["split"] == "dev", "code"]]
        l2_dev = [s.code for s in l2_natives if s.split is Split.DEV]
        reference = [lines(c) for c in l1_dev + l2_dev]
        n = max(0, cfg.negatives.min_dev_negatives - len(l1_dev) - len(l2_dev))

        candidates, info, source = self._candidates(lang, "dev")
        candidates = [
            Candidate(key=c.key, code=c.code, loc=lines(c.code), repo=c.repo) for c in candidates
        ]
        fingerprints = [code_fingerprint(c) for c in l1_codes + [s.code for s in l2_natives]]
        candidates, dropped_dup = deduplicate(candidates, fingerprints)
        seed = derive_seed(cfg.global_seed, "sample", source, str(lang), POOLED_SEED_LABEL)
        result = StratifiedSampler(cfg.negatives.n_bins).sample(reference, candidates, n, seed)

        samples = [
            human_sample(
                problem_key=c.key,
                dataset=source,
                language=lang,
                level=Level.L1,
                code=c.code,
                contamination_risk=True,
            ).model_copy(update={"split": Split.DEV})
            for c in result.selected
        ]
        columns = [*CodeSample.model_fields, "loc", "repo"]
        rows = [
            s.model_dump(mode="json") | {"loc": c.loc, "repo": c.repo}
            for s, c in zip(samples, result.selected, strict=True)
        ]
        df = pd.DataFrame(rows, columns=columns)
        pool = reference + [c.loc for c in result.selected]
        extra = {
            "source": source,
            "seed": seed,
            "line_measure": "count_code_lines (SPEC 10.3)",
            "reference": _loc_stats(reference),
            "reference_parts": {"l1_native_dev": len(l1_dev), "l2_native_dev": len(l2_dev)},
            "selected_loc": _loc_stats([c.loc for c in result.selected]),
            "ks_pool_vs_combined_natives": round(ks_statistic(pool, reference), 4),
            "dropped_duplicates": dropped_dup,
            "candidates_after_filters": len(candidates),
            **info,
            **result.as_dict(),
        }
        if result.moved:
            logger.warning(
                "%s/dev L1+L2: %d samples moved between adjacent bins", lang, result.moved
            )
        ref = pooled_integration_ref(lang)
        ctx.store.write_table(
            ref,
            df,
            ctx.make_manifest(
                ref, n_rows_in=len(candidates), n_rows_out=len(df), n_rows_expected=n, extra=extra
            ),
        )
