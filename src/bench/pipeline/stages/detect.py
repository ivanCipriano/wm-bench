"""Fase ``detect``: punteggi di rilevazione su positivi e negativi (SPEC §13.1, §15.2).

Una cella = (metodo, modello, livello, linguaggio, parte), con la configurazione di default del
metodo (fino all'HPO). Soggetti, un artefatto ciascuno
(``detection/<metodo>/<modello>/<cfg>/<soggetto>/<L>_<lang>_<parte>.parquet``):

- ``positives``: campioni marcati della cella (tutti, compresi ``FAILED`` e ``PARTIAL``, I2);
- ``neg_human``: negativi umani della parte (nativi e integrazione, §10.4);
- ``neg_llm``: baseline senza watermark dello stesso modello;
- ``neg_llm_twin``: baseline gemella, solo per i metodi che la prevedono (MCGMark, D20; è il
  riferimento primario del suo ``fpr_llm``, decisione dell'utente del 9 ottobre 2026);
- ``neg_integration``: integrazione di sviluppo combinata L1+L2 (TODO 3, opzione 2, ADR-011), solo
  nelle celle L2 dev. È per linguaggio, non per livello: sta nella cella L2 dev perché quelle celle
  sono tutte nuove, mentre aggiungerla alle celle L1 dev già fatte le rieseguirebbe per intero.
  Con la calibrazione su L1+L2 sostituisce l'integrazione di L1, i cui punteggi non si riusano;
- ``attacked/<attacco>/<params_hash>``: campioni attaccati (M10, ADR-012), unico soggetto delle
  celle con attacco (``Cell.attack_id``); come i positivi, con il prompt del problema e il messaggio
  atteso del campione.

Contesto di condizionamento (SPEC §9.1): il prompt chat del problema quando esiste (positivi,
negativi LLM, negativi umani nativi con un problema del livello); contesto vuoto per i negativi
senza prompt (integrazione e soluzioni MBPP fuori da MBPP+, D3). Messaggio atteso (MCGMark):
quello del campione per i positivi, dagli identificativi per i negativi (SPEC §9.5).

Una riga per codice (I1), con i campi di ``DetectionRecord`` (``extra`` come JSON) più
``problem_key``, ``sample_index``, ``dataset``, ``source``, ``embed_status`` e ``parent_id``.
``bits_correct`` lo calcola l'adapter (``Detector.bits_correct``, ADR-017 §1).
**Ripresa:** la cartella di lavoro del worker è stabile per cella e soggetto.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any, ClassVar

import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.enums import P8_METHODS, Language
from bench.domain.errors import ConfigError
from bench.domain.models import CodeSample, DetectionRecord, Problem
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.hpo.grid import resolve
from bench.methods.base import DetectInput, Detector
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.generate_baseline import baseline_ref, decoding_for, problems_ref
from bench.pipeline.stages.prepare_data import (
    integration_ref,
    native_ref,
    pooled_integration_ref,
)
from bench.pipeline.stages.watermark import (
    KEY_ID,
    baseline_twin_ref,
    make_adapter,
    twin_config_hash,
    watermarked_ref,
)
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

SUBJECTS = ("positives", "neg_human", "neg_llm", "neg_llm_twin", "neg_integration")
EXTRA_COLUMNS = ["problem_key", "sample_index", "dataset", "source", "embed_status", "parent_id"]
RECORD_COLUMNS = [f for f in DetectionRecord.model_fields if f != "extra"] + ["extra_json"]
OUTPUT_COLUMNS = [*EXTRA_COLUMNS, *RECORD_COLUMNS]


def detection_ref(
    method: str,
    model_id: str,
    cfg_hash: str,
    subject: str,
    level: str,
    language: str,
    split: str,
    key_id: str = KEY_ID,
) -> ArtifactRef:
    """Punteggi di un soggetto di una cella; con una chiave diversa da ``k1`` (T3.1, ADR-014 §3)
    nella sottocartella ``<key_id>/`` della configurazione (i percorsi di k1 non cambiano)."""
    if subject not in SUBJECTS and not subject.startswith("attacked/"):
        raise ConfigError(f"unknown detection subject {subject!r}")
    key = "" if key_id == KEY_ID else f"{key_id}/"
    return ArtifactRef.of(
        "detection" if key_id == KEY_ID else f"detection_{key_id}",
        f"detection/{method}/{model_id}/{cfg_hash}/{key}{subject}/{level}_{language}_{split}"
        ".parquet",
    )


@STAGES.register("detect")
class DetectStage(Stage):
    """Rilevazione su positivi, negativi umani e negativi LLM."""

    name: ClassVar[str] = "detect"
    resources: ClassVar[ResourceClass] = ResourceClass.GPU_NVIDIA
    output_kinds: ClassVar[frozenset[str]] = frozenset({"detection"})
    cell_axes: ClassVar[tuple[str, ...]] = (
        "method",
        "model_id",
        "level",
        "language",
        "split",
        "attack_id",
    )
    sweep_roles: ClassVar[tuple[str, ...]] = ("candidate",)

    @classmethod
    def sweep_cell(cls, cell: Cell) -> bool:
        """Nello sweep le celle con attacco si espandono solo su sviluppo, come la fase ``attack``
        che le produce (ADR-017 §6); le altre come prima. Per i metodi di P8 (ADR-020 §7) anche
        quelle di test, come in ``attack``."""
        return not (cell.attack_id and cell.split == "test") or cell.method in P8_METHODS

    key_id: ClassVar[str] = KEY_ID  # chiave della rilevazione (k2: fasi ``detect_k2``, T3.1)

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config = config
        self._adapters: dict[str, Any] = {}

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        return cls(config)

    def _cfg(self) -> ExperimentConfig:
        if self.config is None:
            raise ConfigError("detect needs the experiment configuration")
        return self.config

    def adapter(self, method: str) -> Any:
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return self._adapters[method]

    @staticmethod
    def _require(cell: Cell) -> tuple[str, str, str, str, str]:
        if not (cell.method and cell.model_id and cell.level and cell.language and cell.split):
            raise ConfigError(
                f"detect needs method, model_id, level, language, split: {cell.key()}"
            )
        return cell.method, cell.model_id, cell.level, cell.language, cell.split

    def cell_config(self, cell: Cell) -> tuple[dict[str, Any], str]:
        """Iperparametri e hash della cella (default senza ``config_hash``, sweep dell'HPO)."""
        hp, cfg_hash, _ = resolve(self._cfg(), self.adapter(str(cell.method)), cell.config_hash)
        return hp, cfg_hash

    def config_hash(self, cell: Cell | str) -> str:
        """Hash della configurazione della cella (con un nome di metodo: il default)."""
        return self.cell_config(Cell(method=cell) if isinstance(cell, str) else cell)[1]

    def cell_subjects(self, cell: Cell) -> tuple[str, ...]:
        """Soggetti di una cella: quello dell'attacco per le celle con attacco."""
        if cell.attack_id:
            from bench.pipeline.stages.attack import attacked_subject

            return (attacked_subject(cell.attack_id, str(cell.attack_params_hash)),)
        method, _, level, _, split = self._require(cell)
        return self.subjects(method, level, split)

    def subjects(self, method: str, level: str = "L1", split: str = "dev") -> tuple[str, ...]:
        """Soggetti di una cella senza attacco: la gemella solo per i metodi che la prevedono,
        l'integrazione combinata solo nelle celle L2 dev."""
        twin = getattr(self.adapter(method), "twin_baseline", False)
        pooled = level == "L2" and split == "dev"
        return tuple(
            s
            for s in SUBJECTS
            if (s != "neg_llm_twin" or twin) and (s != "neg_integration" or pooled)
        )

    def _sample_refs(self, cell: Cell) -> dict[str, list[ArtifactRef]]:
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        if cell.attack_id:
            from bench.pipeline.stages.attack import attacked_ref

            ref = attacked_ref(
                cell.attack_id, str(cell.attack_params_hash), method, model_id, cfg_hash, level,
                language, split,
            )  # fmt: skip
            return {self.cell_subjects(cell)[0]: [ref]}
        lang = Language(language)
        # L1: nativi + integrazione della parte, se la parte ne ha una (SPEC §10.2: Python test usa
        # solo i 928 nativi); L2: solo i nativi di CodeNet (l'integrazione di sviluppo combinata
        # L1+L2 si aggiunge alle celle L1, ADR-011).
        integration = split in self._cfg().negatives.sources.get(lang, {})
        refs: dict[str, list[ArtifactRef]] = {
            "positives": [watermarked_ref(method, model_id, cfg_hash, level, language, split)],
            "neg_human": (
                [native_ref(lang), *([integration_ref(lang, split)] if integration else [])]
                if level == "L1"
                else [native_ref(lang, level)]
            ),
            "neg_llm": [baseline_ref(model_id, level, language, split)],
        }
        subjects = self.subjects(method, level, split)
        if "neg_llm_twin" in subjects:
            twin_hash = twin_config_hash(self._cfg(), self.adapter(method), cfg_hash)
            refs["neg_llm_twin"] = [
                baseline_twin_ref(method, model_id, twin_hash, level, language, split)
            ]
        if "neg_integration" in subjects:
            refs["neg_integration"] = [pooled_integration_ref(Language(language))]
        return refs

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        _, _, level, language, _ = self._require(cell)
        refs = [problems_ref(level, language)]
        for subject_refs in self._sample_refs(cell).values():
            refs.extend(subject_refs)
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        return [
            detection_ref(method, model_id, cfg_hash, s, level, language, split, self.key_id)
            for s in self.cell_subjects(cell)
        ]

    # ------------------------------------------------------------------ campioni
    def _samples(self, ctx: StageContext, cell: Cell, subject: str) -> list[CodeSample]:
        split = str(cell.split)
        frames = [ctx.store.read_table(ref) for ref in self._sample_refs(cell)[subject]]
        table = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if subject == "neg_human":
            table = table[table["split"] == split]  # i nativi contengono entrambe le parti
        fields = list(CodeSample.model_fields)
        rows = table[fields].to_dict(orient="records")
        samples = [CodeSample.model_validate(_clean(r)) for r in rows]
        return sorted(samples, key=lambda s: (s.problem_key, s.sample_index or 0, s.sample_id))

    # ------------------------------------------------------------------ esecuzione
    def run(self, cell: Cell, ctx: StageContext) -> None:
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        adapter = self.adapter(method)
        if not isinstance(adapter, Detector):
            raise ConfigError(f"{method} has no detector")
        model = cfg.models_catalog[model_id]
        hp, cfg_hash = self.cell_config(cell)
        prompts = PromptBuilder.from_config(cfg.prompt)
        problems = {
            r["problem_key"]: Problem.model_validate(r)
            for r in ctx.store.read_table(problems_ref(level, language)).to_dict(orient="records")
        }
        decoding = {**neutral_settings(decoding_for(cfg, level)), "torch_dtype": model.dtype}
        device = "cuda:0" if adapter.gpu_for_detect else "cpu"
        subjects = self.cell_subjects(cell)
        for subject, ref in zip(subjects, self.outputs(cell), strict=True):
            samples = self._samples(ctx, cell, subject)
            inputs = [
                self._input(adapter, model, prompts, problems, sample, subject)
                for sample in samples
            ]
            key = () if self.key_id == KEY_ID else (self.key_id,)
            run_dir = (
                ctx.store.root.joinpath("_runs", "detect", method, model_id, cfg_hash, *key)
                / subject / f"{level}_{language}_{split}"
            )  # fmt: skip
            logger.info("%s %s (%s): %d codes", cell.key(), subject, self.key_id, len(inputs))
            results = adapter.detect_codes(
                inputs, hp, model, self.key_id, decoding, run_dir, device
            )
            self._write(ctx, cell, subject, ref, samples, results, cfg_hash, model_id)

    def _input(
        self,
        adapter: Any,
        model: Any,
        prompts: PromptBuilder,
        problems: dict[str, Problem],
        sample: CodeSample,
        subject: str,
    ) -> DetectInput:
        problem = problems.get(sample.problem_key)
        messages = prompts.build(problem) if problem is not None else None  # D3 senza prompt
        if subject == "positives" or subject.startswith("attacked/"):
            message = sample.expected_message
        else:
            message = adapter.message_for(
                model, sample.problem_key, str(sample.language), sample.sample_index
            )
        return DetectInput(
            item_id=sample.sample_id,
            language=str(sample.language),
            code=sample.code,
            prompt_messages=messages,
            expected_message=message,
        )

    def _write(
        self,
        ctx: StageContext,
        cell: Cell,
        subject: str,
        ref: ArtifactRef,
        samples: list[CodeSample],
        results: list[Any],
        cfg_hash: str,
        model_id: str,
    ) -> None:
        adapter = self.adapter(str(cell.method))
        rows = []
        for sample, result in zip(samples, results, strict=True):
            record = DetectionRecord(
                sample_id=sample.sample_id,
                method=str(cell.method),
                model_id=model_id,
                config_hash=cfg_hash,
                key_id=self.key_id,
                status=result.status,
                score=result.score,
                native_decision=result.native_decision,
                decoded_message=result.decoded_message,
                bits_correct=adapter.bits_correct(result),  # ADR-017 §1
                extra=dict(result.extra or {}),
            )
            dump = record.model_dump(mode="json")
            extra = dump.pop("extra")
            rows.append(
                {
                    "problem_key": sample.problem_key,
                    "sample_index": sample.sample_index,
                    "dataset": sample.dataset,
                    "source": str(sample.source),
                    "embed_status": sample.embed_status,
                    "parent_id": sample.parent_id,
                    **dump,
                    "extra_json": json.dumps(extra, sort_keys=True),
                }
            )
        df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        df["sample_index"] = df["sample_index"].astype("Int64")
        statuses = Counter(df["status"])
        scores = pd.to_numeric(df["score"], errors="coerce")
        extra = {
            "subject": subject,
            "status_counts": dict(statuses),
            "score_summary": {
                "n": int(scores.notna().sum()),
                "mean": float(scores.mean()) if scores.notna().any() else None,
                "min": float(scores.min()) if scores.notna().any() else None,
                "max": float(scores.max()) if scores.notna().any() else None,
            },
            "key_id": self.key_id,
        }
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=len(samples),
            n_rows_out=len(df),
            n_rows_expected=len(samples),
            config_hash=cfg_hash,
            extra=extra,
        )
        ctx.store.write_table(ref, df, manifest)
        logger.info("%s %s: %d records, status %s", cell.key(), subject, len(df), dict(statuses))


def _clean(row: dict[Any, Any]) -> dict[str, Any]:
    """Valori mancanti di pandas → ``None`` per la validazione."""
    return {str(k): (None if _is_missing(v) else v) for k, v in row.items()}


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


__all__ = ["SUBJECTS", "DetectStage", "detection_ref"]
