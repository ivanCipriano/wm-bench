"""Adapter dei metodi (SPEC §7.2; ADR-008).

``MethodAdapter`` è il Template Method comune: costruisce la ``WorkerRequest`` e gli
item, invoca il worker tramite ``WorkerClient``, verifica I1 e normalizza gli stati. Le
sottoclassi dichiarano capacità e traduzione degli iperparametri (dall'audit, SPEC §9.0).
Per i linguaggi non supportati l'adapter **non** invoca il worker: produce righe
``NOT_APPLICABLE`` (SPEC §7.2).
"""

from __future__ import annotations

import dataclasses
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from bench_contracts import SCHEMA_VERSION, WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus, WorkerOp

from bench.config.builder import repo_root
from bench.config.schema import ExperimentConfig, MethodConfig, ModelSpec
from bench.domain.enums import Language, MethodFamily, Source
from bench.domain.errors import ConfigError
from bench.domain.ids import config_hash, derive_seed, sample_id
from bench.domain.models import CodeSample, Problem
from bench.generation.code_extractor import CodeExtractor, FencedCodeExtractor
from bench.generation.hf_generator import generation_seed
from bench.generation.prompt_builder import PromptBuilder
from bench.methods.worker_client import MethodSource, WorkerClient, WorkerRun

logger = logging.getLogger(__name__)

KEY_MODULUS = 2**31


def merge_runs(runs: Sequence[WorkerRun]) -> WorkerRun:
    """Un'unica ``WorkerRun`` da più invocazioni (gruppi di decoding, D40); una sola: identica."""
    if len(runs) == 1:
        return runs[0]
    extra: dict[str, Any] = {}
    for run in runs:
        extra.update(run.extra)
    return WorkerRun(
        results=[r for run in runs for r in run.results],
        missing=sum(run.missing for run in runs),
        attempts=sum(run.attempts for run in runs),
        log_path=runs[0].log_path,
        extra=extra,
    )


@dataclass(frozen=True)
class EmbedRun:
    """Campioni marcati di una chiamata ``embed_from_prompts`` e diagnostica del worker."""

    samples: list[CodeSample]
    worker: WorkerRun | None
    native_hparams: dict[str, Any]
    request: dict[str, Any] | None
    # Misure per campione dell'inserimento (ordine di ``samples``), colonne ``EMBED_COLUMNS``.
    metrics: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    # Candidati ricostruiti da una traiettoria (PromptMark, ADR-009): hash della traiettoria.
    replayed_from: str | None = None


# Colonne aggiuntive dei campioni marcati (oltre a ``CodeSample``), ``None`` se il metodo non le
# misura: siti idonei usati e token generati (MCGMark); iterazioni del ciclo, ripetizioni per forza
# del watermark e per correttezza, test di esempio eseguiti (PromptMark).
EMBED_COLUMNS = (
    "n_sites",
    "n_generated_tokens",
    "n_iterations",
    "n_retries_watermark",
    "n_retries_correctness",
    "n_example_tests",
)


class MethodAdapter(ABC):
    """Adapter di un metodo (SPEC §7.2).

    Args:
        method_cfg: configurazione statica del metodo (``configs/method/<nome>.yaml``).
        cfg: configurazione dell'esperimento (seme globale, prompt, decoding).
        worker: client dei worker.
    """

    name: ClassVar[str]
    family: ClassVar[MethodFamily]
    gpu_for_embed: ClassVar[bool]
    gpu_for_detect: ClassVar[bool]
    secrets: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self, method_cfg: MethodConfig, cfg: ExperimentConfig, worker: WorkerClient
    ) -> None:
        if method_cfg.name != self.name:
            raise ConfigError(f"adapter {self.name} got config of {method_cfg.name}")
        self.method_cfg = method_cfg
        self.cfg = cfg
        self.worker = worker

    # ------------------------------------------------------------------ capacità
    @property
    def supported_languages(self) -> frozenset[Language]:
        """Linguaggi supportati (audit); tutti se la configurazione non li restringe."""
        langs = self.method_cfg.supported_languages
        return frozenset(Language) if langs is None else frozenset(langs)

    def supports(self, language: Language | str) -> bool:
        """``True`` se il metodo si applica al linguaggio."""
        return Language(str(language)) in self.supported_languages

    @property
    def env_name(self) -> str:
        """Ambiente del worker (``configs/envs/envs.yaml``)."""
        return self.method_cfg.env

    def source(self) -> MethodSource:
        """Copia patchata del metodo e cartella da mettere nel ``PYTHONPATH``."""
        root = repo_root() / self.method_cfg.patched_dir
        sub = self.method_cfg.patched_subdir
        return MethodSource(pythonpath=root / sub if sub else root, root=root)

    def source_commit(self) -> str:
        """Commit del submodule della copia patchata (``build/patched/<metodo>.source_commit``).

        Raises:
            ConfigError: se la copia patchata non esiste (``scripts/apply_patches.sh``).
        """
        path = Path(f"{self.source().root}.source_commit")
        if not path.is_file():
            copy = self.source().root.name  # mcss: copia condivisa di multimark
            raise ConfigError(f"{path} not found: run scripts/apply_patches.sh {copy}")
        return path.read_text(encoding="utf-8").strip()

    # ------------------------------------------------------------------ iperparametri
    def default_hparams(self) -> dict[str, Any]:
        """Configurazione di default (nomi del protocollo), usata fino all'HPO."""
        return dict(self.method_cfg.default_hparams)

    @abstractmethod
    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Nomi del protocollo → nomi del repository (dall'audit)."""

    def config_hash(self, hp: dict[str, Any]) -> str:
        """Hash della configurazione effettiva (iperparametri nativi + contratto + commit)."""
        return config_hash(self.to_native_hparams(hp), self.source_commit())

    def twin_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Iperparametri che contano per la baseline gemella (default: tutti). I metodi con
        iperparametri che agiscono solo sul watermark li tolgono, così ogni configurazione usa la
        stessa gemella (MCGMark: ``outlier_scale``, D32)."""
        return dict(hp)

    def key(self, key_id: str) -> int:
        """Chiave segreta (SPEC §9.6): ``derive_seed(global_seed, "wm-key", metodo, key_id)``
        modulo ``2**31``."""
        return derive_seed(self.cfg.global_seed, "wm-key", self.name, key_id) % KEY_MODULUS

    # ------------------------------------------------------------------ worker
    def build_request(
        self,
        op: str,
        model: ModelSpec,
        hp: dict[str, Any],
        key_id: str,
        decoding: dict[str, Any],
        system_prompt: str,
        run_dir: Path,
        device: str,
    ) -> WorkerRequest:
        """``WorkerRequest`` con percorsi stabili in ``run_dir`` (ripresa)."""
        return WorkerRequest(
            schema_version=SCHEMA_VERSION,
            op=op,
            method=self.name,
            model_id=model.model_id,
            model_path=str(model.path),
            tokenizer_path=str(model.tokenizer_path),
            hparams=self.to_native_hparams(hp),
            key=self.key(key_id),
            key_id=key_id,
            decoding=dict(decoding),
            system_prompt=system_prompt,
            items_path=str(run_dir / "items.jsonl"),
            output_path=str(run_dir / "results.jsonl"),
            device=device,
            log_path=str(run_dir / "worker.log"),
        )

    def run_worker(self, request: WorkerRequest, items: Sequence[WorkerItem]) -> WorkerRun:
        """Invoca il worker del metodo (Template Method, passo comune)."""
        return self.worker.run(
            self.env_name, self.name, request, items, source=self.source(), secrets=self.secrets
        )

    def introspect(self) -> dict[str, Any]:
        """Versioni dell'ambiente del worker, per il manifest."""
        return self.worker.introspect(self.env_name, self.name, self.source())


class PromptEmbedder(MethodAdapter):
    """Metodi che inseriscono il watermark durante la generazione (logit o prompt)."""

    # Metodi che generano un campione alla volta (es. MCGMark, che non supporta più sequenze per
    # volta): un item per campione, con seme proprio (D9: accoppiamento con la baseline per
    # problema). Gli altri: un item per problema con n campioni e il seme della baseline.
    one_sample_per_item: ClassVar[bool] = False
    # Metodi con una baseline gemella (es. MCGMark con il prefill della fence): stesso worker,
    # stesso prompt, stessi semi, watermark disattivato (fase ``generate_baseline_twin``).
    twin_baseline: ClassVar[bool] = False

    def seed_scheme(self) -> str:
        """Schema dei semi registrato nel manifest: ``per_problem`` o ``per_sample``."""
        return "per_sample" if self.one_sample_per_item else "per_problem"

    def sample_seed(self, model: ModelSpec, problem: Problem, index: int) -> int:
        """Seme del campione ``index`` (schema ``per_sample``)."""
        return derive_seed(
            self.cfg.global_seed,
            "gen",
            model.model_id,
            problem.problem_key,
            str(problem.language),
            index,
        )

    def expected_message(self, model: ModelSpec, problem: Problem, index: int) -> str | None:
        """Messaggio atteso del campione (solo metodi multi-bit)."""
        return None

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Valori di ``EMBED_COLUMNS`` dal risultato del worker (``None`` se non misurati)."""
        extra = result.extra if result is not None else {}
        return {name: extra.get(name) for name in EMBED_COLUMNS}

    def request_hparams(self, problems: Sequence[Problem]) -> dict[str, Any]:
        """Parametri nativi in più che dipendono dai problemi (es. dal livello), non dalla
        configurazione: entrano nella richiesta al worker e nel manifest, **non** nel
        ``config_hash``, così la stessa configurazione ha lo stesso hash su tutti i livelli."""
        return {}

    def embed_from_prompts(
        self,
        problems: Sequence[Problem],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        n: int,
        prompts: PromptBuilder,
        run_dir: Path,
        device: str = "cuda:0",
        extractor: CodeExtractor | None = None,
        watermark: bool = True,
        decoding_by_dataset: dict[str, dict[str, Any]] | None = None,
    ) -> EmbedRun:
        """N campioni marcati per problema, con codice estratto (regola unica D4).

        I problemi di linguaggi non supportati danno N righe ``NOT_APPLICABLE`` senza worker.
        Con ``watermark=False`` (solo metodi con ``twin_baseline``) il worker genera la baseline
        gemella: stessa pipeline del metodo con il watermark disattivato (``hparams.watermark``),
        campioni ``llm_baseline`` con ``method`` valorizzato.

        ``decoding_by_dataset`` dà il decoding dei dataset che non usano quello della cella (D40:
        ClassEval con 2.048 token): i loro problemi vanno al worker in un'invocazione a parte, con
        la sua cartella ``run_dir/decoding_<dataset>`` (ripresa), e i risultati si uniscono.
        """
        if not watermark and not self.twin_baseline:
            raise ConfigError(f"{self.name} has no twin baseline")
        extractor = extractor or FencedCodeExtractor()
        native = self.to_native_hparams(hp)
        if not watermark:
            native = {**native, "watermark": False}
        seed_of = self._seed_function(problems, model)
        supported = [p for p in problems if self.supports(p.language)]
        native = {**native, **self.request_hparams(supported)}
        results: dict[tuple[str, int], WorkerResult] = {}
        worker_run: WorkerRun | None = None
        request_dict: dict[str, Any] | None = None
        overrides = decoding_by_dataset or {}
        groups: dict[str | None, list[Problem]] = {}
        for p in supported:
            groups.setdefault(p.dataset if p.dataset in overrides else None, []).append(p)
        runs: list[WorkerRun] = []
        for dataset, group in sorted(groups.items(), key=lambda kv: kv[0] or ""):
            item_decoding = dict(decoding if dataset is None else overrides[dataset])
            if self.one_sample_per_item:
                item_decoding["num_return_sequences"] = 1
            group_dir = run_dir if dataset is None else run_dir / f"decoding_{dataset}"
            group_dir.mkdir(parents=True, exist_ok=True)
            request = self.build_request(
                WorkerOp.EMBED,
                model,
                hp,
                key_id,
                item_decoding,
                prompts.system_prompt,
                group_dir,
                device,
            )
            if native != request.hparams:  # gemella o parametri del livello
                request = dataclasses.replace(request, hparams=native)
            if request_dict is None or dataset is None:
                request_dict = request.to_dict()
            items = self._embed_items(group, model, prompts, n, seed_of)
            runs.append(self.run_worker(request, items))
        if runs:
            worker_run = merge_runs(runs)
            results = self._index_results(worker_run)
            if overrides and request_dict is not None:
                request_dict = {**request_dict, "decoding_by_dataset": dict(overrides)}
        samples, metrics = self.samples_from_results(
            problems, results, hp, model, key_id, n, extractor, watermark
        )
        return EmbedRun(
            samples=samples,
            worker=worker_run,
            native_hparams=native,
            request=request_dict,
            metrics=metrics,
        )

    def rewrite_items(
        self,
        items: Sequence[WorkerItem],
        problems: Sequence[Problem],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        system_prompt: str,
        run_dir: Path,
        device: str = "cuda:0",
    ) -> WorkerRun:
        """Generazione marcata da messaggi dati (T3.1, ADR-014 §3): un campione per item
        (``n = 1``), con la chiave ``key_id`` e la configurazione ``hp``; i parametri del livello
        (:meth:`request_hparams`) vengono da ``problems``. Ritorna i risultati grezzi del worker."""
        native = {**self.to_native_hparams(hp), **self.request_hparams(problems)}
        request = self.build_request(
            WorkerOp.EMBED,
            model,
            hp,
            key_id,
            {**decoding, "num_return_sequences": 1},
            system_prompt,
            run_dir,
            device,
        )
        if native != request.hparams:
            request = dataclasses.replace(request, hparams=native)
        return self.run_worker(request, list(items))

    def _seed_function(self, problems: Sequence[Problem], model: ModelSpec) -> Any:
        """Seme di un campione: del campione (un campione per item) o del problema."""
        problem_seeds = {
            p.problem_key: generation_seed(
                self.cfg.global_seed, model.model_id, p.problem_key, p.language
            )
            for p in problems
        }

        def seed_of(problem: Problem, index: int) -> int:
            if self.one_sample_per_item:
                return self.sample_seed(model, problem, index)
            return problem_seeds[problem.problem_key]

        return seed_of

    def samples_from_results(
        self,
        problems: Sequence[Problem],
        results: dict[tuple[str, int], WorkerResult],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        n: int,
        extractor: CodeExtractor | None = None,
        watermark: bool = True,
    ) -> tuple[list[CodeSample], list[dict[str, Any]]]:
        """Campioni e misure d'inserimento dai risultati del worker per ``(problema, indice)``.

        Un problema senza risultati (linguaggio non supportato) dà N righe ``NOT_APPLICABLE``.
        """
        extractor = extractor or FencedCodeExtractor()
        cfg_hash = self.config_hash(hp)
        seed_of = self._seed_function(problems, model)
        samples = []
        metrics = []
        for problem in problems:
            for index in range(n):
                found = results.get((problem.problem_key, index))
                metrics.append(self.embed_metrics(found))
                if found is None:  # linguaggio non supportato
                    status, raw = EmbedStatus.NOT_APPLICABLE, None
                else:
                    status, raw = found.status, found.raw_output
                if raw is not None and status in (EmbedStatus.OK, EmbedStatus.PARTIAL):
                    code, ok = extractor.extract(raw, problem)
                else:
                    code, ok = "", False
                samples.append(
                    self._sample(
                        problem,
                        model,
                        cfg_hash,
                        key_id,
                        index,
                        seed_of(problem, index),
                        raw,
                        code,
                        ok,
                        status,
                        self.expected_message(model, problem, index),
                        watermark,
                    )
                )
        return samples, metrics

    def _index_results(self, worker_run: WorkerRun) -> dict[tuple[str, int], WorkerResult]:
        """Risultati del worker per ``(problem_key, sample_index)``."""
        results: dict[tuple[str, int], WorkerResult] = {}
        for worker_result in worker_run.results:
            if self.one_sample_per_item:
                problem_key, _, index_text = worker_result.item_id.rpartition("#")
                results[(problem_key, int(index_text))] = worker_result
            else:
                key = (worker_result.item_id, int(worker_result.sample_index or 0))
                results[key] = worker_result
        return results

    def _embed_items(
        self,
        problems: Sequence[Problem],
        model: ModelSpec,
        prompts: PromptBuilder,
        n: int,
        seed_of: Any,
    ) -> list[WorkerItem]:
        """Item del worker: uno per problema (n campioni) o uno per campione."""
        items: list[WorkerItem] = []
        for p in problems:
            messages = prompts.build(p)
            if self.one_sample_per_item:
                items += [
                    WorkerItem(
                        item_id=f"{p.problem_key}#{i}",
                        language=str(p.language),
                        seed=seed_of(p, i),
                        prompt_messages=messages,
                        code=None,
                        context_prompt=None,
                        expected_message=self.expected_message(model, p, i),
                        n=1,
                    )
                    for i in range(n)
                ]
            else:
                items.append(
                    WorkerItem(
                        item_id=p.problem_key,
                        language=str(p.language),
                        seed=seed_of(p, 0),
                        prompt_messages=messages,
                        code=None,
                        context_prompt=None,
                        expected_message=None,
                        n=n,
                    )
                )
        return items

    def _sample(
        self,
        problem: Problem,
        model: ModelSpec,
        cfg_hash: str,
        key_id: str,
        index: int,
        seed: int,
        raw: str | None,
        code: str,
        ok: bool,
        status: str,
        expected_message: str | None = None,
        watermark: bool = True,
    ) -> CodeSample:
        # Baseline gemella: sorgente baseline, metodo e configurazione per distinguerla dalla
        # baseline normale, nessuna chiave.
        source = Source.LLM_WATERMARKED if watermark else Source.LLM_BASELINE
        key = key_id if watermark else None
        embed_status = status if watermark or status != EmbedStatus.OK else None
        return CodeSample(
            sample_id=sample_id(
                source=source,
                problem_key=problem.problem_key,
                language=problem.language,
                model_id=model.model_id,
                method=self.name,
                config_hash=cfg_hash,
                key_id=key,
                sample_index=index,
            ),
            problem_key=problem.problem_key,
            dataset=problem.dataset,
            language=problem.language,
            level=problem.level,
            split=problem.split,
            source=source,
            model_id=model.model_id,
            method=self.name,
            config_hash=cfg_hash,
            key_id=key,
            sample_index=index,
            seed=seed,
            raw_output=raw,
            code=code,
            extraction_ok=ok,
            embed_status=embed_status,
            expected_message=expected_message,
            parent_id=None,
            attack_id=None,
            attack_params_hash=None,
            attack_status=None,
            contamination_risk=problem.contamination_risk,
        )


@dataclass(frozen=True)
class DetectInput:
    """Codice da valutare: identità, linguaggio e contesto di condizionamento (SPEC §9.1)."""

    item_id: str
    language: str
    code: str
    prompt_messages: list[dict[str, str]] | None = None
    context_prompt: str | None = None
    expected_message: str | None = None


class CodeEmbedder(MethodAdapter):
    """Metodi post-hoc che marcano codice esistente (SPEC §7.2; ACW).

    L'input sono i campioni della baseline (§9.2): un item per campione, con il codice estratto;
    l'output è un campione ``llm_watermarked`` per ogni campione della baseline, con ``parent_id``
    uguale al campione di partenza.
    """

    def embed_from_code(
        self,
        samples: Sequence[CodeSample],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        run_dir: Path,
        device: str = "cpu",
    ) -> EmbedRun:
        """Un campione marcato per campione della baseline; ``NOT_APPLICABLE`` senza worker per i
        linguaggi non supportati."""
        native = self.to_native_hparams(hp)
        cfg_hash = self.config_hash(hp)
        supported = [s for s in samples if self.supports(s.language)]
        results: dict[str, WorkerResult] = {}
        worker_run: WorkerRun | None = None
        request_dict: dict[str, Any] | None = None
        if supported:
            request = self.build_request(WorkerOp.EMBED, model, hp, key_id, {}, "", run_dir, device)
            request_dict = request.to_dict()
            items = [
                WorkerItem(
                    item_id=s.sample_id,
                    language=str(s.language),
                    seed=int(s.seed or 0),
                    prompt_messages=None,
                    code=s.code,
                    context_prompt=None,
                    expected_message=None,
                    n=1,
                )
                for s in supported
            ]
            worker_run = self.run_worker(request, items)
            results = {r.item_id: r for r in worker_run.results}
        out: list[CodeSample] = []
        metrics: list[dict[str, Any]] = []
        for parent in samples:
            found = results.get(parent.sample_id)
            status = EmbedStatus.NOT_APPLICABLE if found is None else found.status
            if found is None:  # linguaggio non supportato
                code = ""
            elif status == EmbedStatus.OK:
                code = found.code or ""
            else:
                # Inserimento non riuscito (es. ACW: nessuna regola applicabile): il codice in
                # uscita dal metodo è quello di partenza, che conta per Pass@1 (I2 per il TPR).
                code = parent.code
            metrics.append(self.embed_metrics(found))
            out.append(
                CodeSample(
                    sample_id=sample_id(
                        source=Source.LLM_WATERMARKED,
                        problem_key=parent.problem_key,
                        language=parent.language,
                        model_id=parent.model_id,
                        method=self.name,
                        config_hash=cfg_hash,
                        key_id=key_id,
                        sample_index=parent.sample_index,
                        parent_id=parent.sample_id,
                    ),
                    problem_key=parent.problem_key,
                    dataset=parent.dataset,
                    language=parent.language,
                    level=parent.level,
                    split=parent.split,
                    source=Source.LLM_WATERMARKED,
                    model_id=parent.model_id,
                    method=self.name,
                    config_hash=cfg_hash,
                    key_id=key_id,
                    sample_index=parent.sample_index,
                    seed=parent.seed,
                    raw_output=None,
                    code=code,
                    extraction_ok=parent.extraction_ok,
                    embed_status=status,
                    expected_message=None,
                    parent_id=parent.sample_id,
                    attack_id=None,
                    attack_params_hash=None,
                    attack_status=None,
                    contamination_risk=parent.contamination_risk,
                )
            )
        return EmbedRun(
            samples=out,
            worker=worker_run,
            native_hparams=native,
            request=request_dict,
            metrics=metrics,
        )

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Valori di ``EMBED_COLUMNS`` dal risultato del worker (``None`` se non misurati)."""
        extra = result.extra if result is not None else {}
        return {name: extra.get(name) for name in EMBED_COLUMNS}

    def seed_scheme(self) -> str:
        """Nessuna generazione: il seme è quello del campione della baseline."""
        return "baseline"


class Detector(MethodAdapter):
    """Metodi con rilevazione (tutti): un punteggio per codice, più alto = più marcato."""

    # Punteggi secondari (varianti del paper, regola delle discrepanze in
    # docs/decisions/method-integration-rules.md): nome → chiave di ``DetectionRecord.extra``.
    # Ognuno ha la sua soglia (fase calibrate) e le sue metriche ``tpr_at_fpr_<nome>`` e
    # ``auroc_<nome>`` (fase metrics).
    secondary_scores: ClassVar[dict[str, str]] = {}
    # Punteggio principale preso da ``DetectionRecord.extra`` invece che dal punteggio nativo del
    # codice (secondo caso della regola delle discrepanze, es. STONE, D16). Il punteggio nativo
    # resta disponibile come secondario con il nome ``native_score_name``. ``None`` = nativo.
    primary_score: ClassVar[str | None] = None
    native_score_name: ClassVar[str] = "native"
    # Lunghezza del messaggio dei metodi multi-bit (ADR-017 §2): MCGMark 12 (D1), ``mcss`` e
    # ``multimark`` 24; ``None`` per i metodi senza messaggio.
    message_bits: ClassVar[int | None] = None

    def secondary_score(self, name: str, extra: dict[str, Any]) -> float | None:
        """Punteggio secondario dall'``extra`` di una rilevazione (più alto = più marcato)."""
        value = extra.get(self.secondary_scores[name])
        return None if value is None else float(value)

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Messaggio atteso di un codice qualunque (anche negativo) dai suoi identificativi;
        ``None`` per i metodi senza messaggio (MCGMark lo ridefinisce, SPEC §9.5)."""
        return None

    def bits_correct(self, result: WorkerResult) -> int | None:
        """Bit del messaggio decodificati correttamente (colonna ``bits_correct`` della fase
        ``detect``, ADR-017 §1).

        Default (il comportamento di prima, MCGMark, D1): ``None`` se mancano il messaggio
        decodificato o il punteggio, altrimenti il punteggio, che è il numero di bit uguali al
        messaggio atteso. I metodi con un punteggio che non conta bit (``mcss``, ``multimark``) lo
        ridefiniscono leggendo ``extra["bits_correct"]``.
        """
        if result.decoded_message is None or result.score is None:
            return None
        return int(result.score)

    def detect_codes(
        self,
        inputs: Sequence[DetectInput],
        hp: dict[str, Any],
        model: ModelSpec,
        key_id: str,
        decoding: dict[str, Any],
        run_dir: Path,
        device: str = "cuda:0",
    ) -> list[WorkerResult]:
        """Un ``WorkerResult`` per input, nell'ordine dato (I1).

        I linguaggi non supportati danno ``NOT_APPLICABLE`` senza invocare il worker.
        """
        supported = [x for x in inputs if self.supports(x.language)]
        found: dict[str, WorkerResult] = {}
        if supported:
            request = self.build_request(
                WorkerOp.DETECT, model, hp, key_id, decoding, "", run_dir, device
            )
            items = [
                WorkerItem(
                    item_id=x.item_id,
                    language=str(x.language),
                    seed=0,
                    prompt_messages=x.prompt_messages,
                    code=x.code,
                    context_prompt=x.context_prompt,
                    expected_message=x.expected_message,
                    n=1,
                )
                for x in supported
            ]
            for result in self.run_worker(request, items).results:
                found[result.item_id] = result
        return [
            found.get(x.item_id)
            or WorkerResult(
                item_id=x.item_id,
                sample_index=None,
                status=DetectStatus.NOT_APPLICABLE,
                raw_output=None,
                code=None,
                score=None,
                native_decision=None,
                decoded_message=None,
            )
            for x in inputs
        ]
