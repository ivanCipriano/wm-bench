"""Work chains of the closing (milestones M13, M14, SWEET): steps, state and submission.

Decisions of the user of 30 October 2026 (``docs/milestone_logs/M13_M14_plan.md``):

- a **step** is one ``bench submit`` (stage + Hydra overrides) with an owner (``ivan`` or
  ``simone``): each one launches only their own steps, with their 10 slots (MaxSubmit);
- a step is **done** when all the outputs of its cells exist (the same that the stage would skip):
  launching again does not redo completed work. The ``once`` steps (a choice redone with
  ``force=true``) are done when one of their submissions ended successfully;
- a step starts when the steps it depends on are done, or at once with ``--dependency=afterok`` on
  the jobs of those steps still active; a pending job with ``DependencyNeverSatisfied`` (a previous
  step failed) is cancelled and the step is retried, without the cancellation using one of its
  attempts (the failure is upstream);
- a step that depends on a ``FAILED`` step (3 attempts, no active job), even indirectly, is not
  queued: it is ``DEP_FAILED`` (stopped, like ``FAILED``), and its jobs still waiting for that
  dependency are cancelled without counting an attempt (decision of the user of 27 November 2026,
  P7.a: before, they ended up queued behind jobs that would never start);
- the detection stays on ``gpuq`` (``bench.pipeline.submit.DETECT_STAGES``); the generation can go
  to ``aiq`` (``gpu="auto"``: the partition with fewer pending jobs), and once the GPU of a step is
  chosen it stays the same in the following attempts (a cell all on one GPU type);
- the ACW steps on L2 test and L3 start only with ``--with-acw`` (Sourcery licence confirmed by the
  user).

Mandatory order of SWEET: extension D31 (a row of ``docs/deviations.md``) on L1 and L2 dev →
thresholds and choice on L1+L2 → freeze → phase 0 on the test split → attacks T1-T4 → M12 → L2 test
and L3; no step on the test split before the freeze (the test steps depend on ``sweet/freeze``).

Post-hoc methods ``mcss`` and ``multimark`` (phase P6 of ``PIPELINE_metodo.md`` v1.3.16, the
specification of the MultiMark library, ``third_party/multimark``; decisions of the user of 24
November 2026; :func:`posthoc_steps`): only the steps on the test split, which stay not plannable
("held") until the method is frozen (the ``CellPlanner`` refuses them, ADR-019). Freeze, second key
on dev and ``freeze_k2`` are outside the chains (``scripts/run_p6.sh``). Three configurations
(``mcss`` main, ``multimark`` prudent and high_capacity: one ``multimark`` step covers both),
everything on CPU except perplexity, ``adversarial_unixcoder`` and T2.2; L1 test with the complete
suite, L2 test with the set S plus T1.6, T2.4k and T2.5, L3 = ClassEval only
(``posthoc_datasets=[classeval]``) with T2.4k, T2.5, T1.4 natural r = 1.0 and T1.6 convert.

P7.a (``PIPELINE_metodo.md`` v1.3.18, ADR-018 §5; :func:`p7a_steps`): T1.6 and T2.5 on L1 and L2
test, Python only, for ACW, STONE and MCGMark (owner ivan), at the end of :func:`all_steps`; they
are launched with ``--only``.

Attributes:
    logger: Logger of the module.
    OWNERS: People who launch the steps, each with their own queue slots.
    MAX_JOBS: MaxSubmit per user (cluster_info §4).
    MAX_ATTEMPTS: Submissions of a step before it is ``FAILED``.
    LANGS: Hydra list of the languages of each method.
    METHOD_OWNER: Owner of the steps of each method.
    DETECT_JOBS: Detection jobs per step, when not 2: the detection of SWEET (with Qwen) is the
        bottleneck of the chains (overall estimate, ``M13_closing_cost_4.txt``); at most the free
        slots.
    POSTHOC: Post-hoc methods of the P6 registry.
    POSTHOC_ATTACKS: Attacks of the post-hoc methods on the test split per level (point 5 of
        ``PIPELINE_metodo.md`` v1.3.16); T3.1 apart (:func:`t3_1_steps`).
    POSTHOC_POINTS: Chosen points (``attack_params_hash``, ``attack_points``) of the attacks that do
        not run with the whole grid; ``tests/unit/test_chains.py`` checks the parameters again.
    POSTHOC_L3_DATASETS: Datasets of the post-hoc methods on L3.
    P7A_METHODS: Methods of P7.a (``PIPELINE_metodo.md`` v1.3.18, decisions of the user of 26
        November 2026; ADR-018 §5): T1.6 and T2.5 on the test split of the Python methods of owner
        ivan, Python only, L1 and L2, with the frozen configurations and thresholds.
    P7A_ATTACKS: Attacks of P7.a (T1.6 and T2.5).
    P7A_LEVELS: Levels whose test split P7.a covers (L1 and L2).
    P7A_REDUCED: Points of the reduced variant of ACW (steps ``<attack>-reduced``): T1.6 caps =
        convert and T2.5 n = 2, position = around.
    SWEET_ATTACKS: Attacks of SWEET on L1 test.
    ACTIVE: SLURM states of an active job.
    FAILED: SLURM states of a failed job.
    QUERY_TIMEOUT_S: Time limit of the SLURM queries and cancellations, in seconds (P7.a, 27
        November 2026: one round of the loop got stuck without errors); a timeout is an error like
        the others and the loop tries again at the next round.
    SUBMIT_TIMEOUT_S: Time limit of ``bench submit``, in seconds; when it expires
        :class:`SubmitTimeout` stops the loop (the job may have been submitted without the state
        knowing it: ``squeue`` must be checked).
    SOURCERY_TOKEN_FILE: Sourcery token file of ACW.
    SOURCERY_TOKEN_MAX_DAYS: Age beyond which the estimate and the rounds warn about the token: the
        trials expired after about 15 days (26 October → 10 November; 10 November → failures of 27
        November).
    DoneCheck: Completion check of a step; ``None`` means not plannable yet (for example a method
        not frozen).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

OWNERS = ("ivan", "simone")
MAX_JOBS = 10
MAX_ATTEMPTS = 3
LANGS = {
    "sweet": "[python,java,cpp,javascript]",
    "stone": "[python,java,cpp]",
    "mcgmark": "[python]",
    "promptmark": "[python]",
    "acw": "[python]",
    "mcss": "[python]",
    "multimark": "[python]",
}
METHOD_OWNER = {"sweet": "simone", "promptmark": "simone", "stone": "ivan", "mcgmark": "ivan",
                "acw": "ivan", "mcss": "ivan", "multimark": "ivan"}  # fmt: skip
DETECT_JOBS = {"sweet": 8}
POSTHOC = ("mcss", "multimark")
POSTHOC_ATTACKS = {
    "L1": ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5", "T1.6", "T2.1", "T2.2", "T2.4", "T2.5",
           "T4.1"),
    "L2": ("T1.4", "T1.5", "T1.6", "T2.1", "T2.4", "T2.4k", "T2.5", "T4.1"),
    "L3": ("T1.4", "T1.6", "T2.4k", "T2.5"),
}  # fmt: skip
POSTHOC_POINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "L2": {
        "T1.4": ("23f6be2801c3", "e2770ff72bae"),  # natural r = 1.0; random r = 0.5
        "T1.5": ("705d07d343b2",),  # k = 5
        "T2.1": ("f39d410e0723",),  # b = all
        "T2.4": ("214ddb2cb794",),  # p = 0.5
        "T4.1": ("fe396d74371a",),  # rename = true
    },
    "L3": {
        "T1.4": ("23f6be2801c3",),  # natural r = 1.0
        "T1.6": ("9ad68973c317",),  # convert
    },
}
POSTHOC_L3_DATASETS = "[classeval]"
P7A_METHODS = ("acw", "stone", "mcgmark")
P7A_ATTACKS = ("T1.6", "T2.5")
P7A_LEVELS = ("L1", "L2")
P7A_REDUCED: dict[str, tuple[str, ...]] = {
    "T1.6": ("9ad68973c317",),  # caps = convert
    "T2.5": ("9528392ed687",),  # n = 2, position = around
}
SWEET_ATTACKS = ("T1.1", "T1.2", "T1.3", "T1.4", "T1.5", "T2.1", "T2.2", "T2.4", "T4.1", "T4.2")
ACTIVE = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "RESIZING", "SUSPENDED")
FAILED = ("FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE",
          "PREEMPTED")  # fmt: skip
QUERY_TIMEOUT_S = 300
SUBMIT_TIMEOUT_S = 1800
SOURCERY_TOKEN_FILE = Path.home() / ".config" / "wmb" / "sourcery_token"
SOURCERY_TOKEN_MAX_DAYS = 12


class SubmitTimeout(RuntimeError):
    """``bench submit`` did not answer within :data:`SUBMIT_TIMEOUT_S`."""


def sourcery_token_warning(
    path: Path | None = None, now: float | None = None, max_days: float = SOURCERY_TOKEN_MAX_DAYS
) -> str | None:
    """Returns a warning if the Sourcery token file is missing or older than ``max_days`` days.

    The age comes from the modification date, that is from the last ``update_sourcery_token.sh``.
    The content of the file is never read.

    Args:
        path: Token file; :data:`SOURCERY_TOKEN_FILE` if ``None``.
        now: Current time in seconds since the epoch; the clock if ``None``.
        max_days: Age in days beyond which the warning is given.

    Returns:
        The warning, or ``None`` if the token is recent.
    """
    import time

    path = SOURCERY_TOKEN_FILE if path is None else path
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return f"WARNING: Sourcery token file {path} not found (ACW detect needs it)"
    age = ((time.time() if now is None else now) - mtime) / 86400
    if age > max_days:
        return (
            f"WARNING: Sourcery token file {path} is {age:.1f} days old (> {max_days:g}): the "
            "trial may have expired; check the canary or renew with "
            "scripts/update_sourcery_token.sh before launching ACW"
        )
    return None


@dataclass(frozen=True)
class Step:
    """One ``bench submit``.

    Attributes:
        key: Unique identifier (``<chain>/<step>``).
        owner: Who launches it (``ivan`` or ``simone``).
        stage: Pipeline stage submitted.
        overrides: Hydra overrides (besides ``stage=``).
        jobs: Maximum number of parallel jobs.
        needs: Keys of the steps it depends on.
        gpu: ``None`` (CPU or detection), ``"a100"`` or ``"auto"`` (generation: gpuq or aiq).
        once: Done when one submission ended successfully (a choice redone with ``force``).
        acw: ACW step on new data (only with ``--with-acw``).
    """

    key: str
    owner: str
    stage: str
    overrides: tuple[str, ...]
    jobs: int = 1
    needs: tuple[str, ...] = ()
    gpu: str | None = None
    once: bool = False
    acw: bool = False

    @property
    def chain(self) -> str:
        """Returns the chain of the step: the key without its last part."""
        return self.key.rsplit("/", 1)[0]


DoneCheck = Callable[[Step], bool | None]


def _test(
    method: str, level: str, attacks: str = "[]", languages: str | None = None
) -> tuple[str, ...]:
    """Returns the overrides of the test split of a method on a level.

    Post-hoc methods on L3 get only the ClassEval problems.

    Args:
        method: Name of the method (a key of :data:`LANGS`).
        level: Data level (``L1``, ``L2`` or ``L3``).
        attacks: Hydra list of the attacks.
        languages: Hydra list of the languages, instead of those of the method.

    Returns:
        The overrides.
    """
    posthoc_l3 = method in POSTHOC and level == "L3"
    only = (f"posthoc_datasets={POSTHOC_L3_DATASETS}",) if posthoc_l3 else ()
    langs = languages or LANGS[method]
    return (f"methods=[{method}]", f"levels=[{level}]", "splits=[test]",
            f"languages={langs}", f"attacks={attacks}", *only)  # fmt: skip


def _image(wmb: str) -> tuple[str, ...]:
    """Returns the overrides of the L3 sandbox image under the data folder ``wmb``."""
    return (f"execution.image_sif={wmb}/containers/sandbox_l3.sif",
            f"execution.image_dir={wmb}/containers/sandbox_l3_dir")  # fmt: skip


def baseline_steps(wmb: str) -> list[Step]:
    """Returns the prerequisite steps: baseline and canonical solutions of L2 test and L3.

    Those of L2 test were already done in M9, those of L3 in M13.

    They include the negative control of T2.2(b) (D34): the L1 test baseline rewritten once for all
    the methods.

    Args:
        wmb: Data folder on the cluster (``$WMB``).

    Returns:
        The steps.
    """
    l3 = ("levels=[L3]", "splits=[test]")
    l2 = ("levels=[L2]", "splits=[test]")
    l1 = ("levels=[L1]", "splits=[test]")
    return [
        Step("base/L1/baseline", "ivan", "generate_baseline", l1, jobs=8, gpu="auto"),
        Step(
            "base/L1/execute",
            "ivan",
            "execute",
            (*l1, "execution.sources=[llm_baseline]"),
            jobs=2,
            needs=("base/L1/baseline",),
        ),  # fmt: skip
        # negative control of T2.2(b) (D34): L1 test baseline rewritten, once for everyone
        Step(
            "base/L1/T2.2/control_attack",
            "simone",
            "attack_baseline",
            (*l1, "languages=[python,java,cpp,javascript]", "attacks=[T2.2]"),
            jobs=2,
            gpu="auto",
            needs=("base/L1/baseline",),
        ),  # fmt: skip
        Step("base/L2/baseline", "ivan", "generate_baseline", l2, jobs=8, gpu="auto"),
        Step(
            "base/L2/execute",
            "ivan",
            "execute",
            (*l2, "execution.sources=[llm_baseline]"),
            jobs=2,
            needs=("base/L2/baseline",),
        ),  # fmt: skip
        Step(
            "base/L3/canonical",
            "ivan",
            "execute",
            (*l3, *_image(wmb), "execution.sources=[canonical]"),
        ),  # fmt: skip
        Step("base/L3/baseline", "ivan", "generate_baseline", l3, jobs=8, gpu="auto"),
        Step(
            "base/L3/execute",
            "ivan",
            "execute",
            (*l3, *_image(wmb), "execution.sources=[llm_baseline]"),
            jobs=2,
            needs=("base/L3/baseline",),
        ),  # fmt: skip
    ]


def test_phase(method: str, level: str, wmb: str, after: Sequence[str] = ()) -> list[Step]:
    """Returns phase 0 of a frozen method on a level (ADR-013).

    The steps are [twin], watermark, execute, detect, metrics. Post-hoc methods and ACW use no GPU
    for watermark (static proposer).

    Args:
        method: Name of the method (a key of :data:`METHOD_OWNER`).
        level: Data level (``L1``, ``L2`` or ``L3``).
        wmb: Data folder on the cluster (``$WMB``).
        after: Steps everything depends on (for example the freeze of SWEET).

    Returns:
        The steps.
    """
    owner, prefix = METHOD_OWNER[method], f"{method}/{level}"
    test = _test(method, level)
    base = (f"base/{level}/baseline",)
    base_exec = (f"base/{level}/execute",)
    image = _image(wmb) if level == "L3" else ()
    acw = method == "acw" and level in ("L2", "L3")
    gpu = None if method == "acw" or method in POSTHOC else "auto"  # post-hoc: static proposer
    steps: list[Step] = []
    first = (*after, *base)
    sources = "[llm_watermarked]"
    marked: tuple[str, ...] = (f"{prefix}/watermark",)
    if method == "mcgmark":
        steps.append(Step(f"{prefix}/twin", owner, "generate_baseline_twin", test, jobs=2,
                          needs=first, gpu=gpu))  # fmt: skip
        sources = "[llm_watermarked,baseline_twin]"
        marked = (*marked, f"{prefix}/twin")
    steps += [
        Step(
            f"{prefix}/watermark", owner, "watermark", test, jobs=4, needs=first, gpu=gpu, acw=acw
        ),  # fmt: skip
        Step(
            f"{prefix}/execute",
            owner,
            "execute",
            (*test, *image, f"execution.sources={sources}"),
            jobs=2,
            needs=marked,
            acw=acw,
        ),  # fmt: skip
        Step(
            f"{prefix}/detect",
            owner,
            "detect",
            test,
            jobs=DETECT_JOBS.get(method, 2),
            needs=marked,
            acw=acw,
        ),  # fmt: skip
        Step(
            f"{prefix}/metrics",
            owner,
            "metrics",
            (*test, "detection.threshold_levels=[L1,L2]"),
            needs=(f"{prefix}/execute", f"{prefix}/detect", *base_exec),
            acw=acw,
        ),  # fmt: skip
    ]
    return steps


def attack_steps(
    method: str,
    attack: str,
    level: str,
    wmb: str,
    points: Sequence[str] = (),
    languages: str | None = None,
    clean_needs: bool = True,
    suffix: str = "",
    acw: bool | None = None,
    after: Sequence[str] = (),
) -> list[Step]:
    """Returns the steps of one attack on the test split of a level (M10, M11).

    The steps are attack, execute, detect and metrics.

    With ``points`` only those points of the attack (``attack_points``, P6). The arguments of P7.a
    leave the steps as before with their defaults.

    Args:
        method: Name of the method (a key of :data:`METHOD_OWNER`).
        attack: ID of the attack (for example ``T2.5``).
        level: Data level (``L1``, ``L2`` or ``L3``).
        wmb: Data folder on the cluster (``$WMB``).
        points: ``attack_params_hash`` of the chosen points; all if empty.
        languages: Hydra list of the languages, instead of those of the method.
        clean_needs: ``False`` for no dependency on the steps without an attack of the level (on L1
            the five methods ran them outside the chains, in M10: the artifacts exist and the stages
            read them).
        suffix: Suffix of the chain name (``<attack><suffix>``, for example the reduced variant of
            ACW).
        acw: Value of ``Step.acw``, instead of the ACW rule (L2 and L3).
        after: Additional steps the attack depends on (P7.a: the complete variant of ACW after the
            reduced one).

    Returns:
        The steps.
    """
    owner, prefix = METHOD_OWNER[method], f"{method}/{level}/{attack}{suffix}"
    chosen = (f"attack_points=[{','.join(repr(h) for h in points)}]",) if points else ()
    test = (*_test(method, level, f"[{attack}]", languages), *chosen)
    image = _image(wmb) if level == "L3" else ()
    if acw is None:
        acw = method == "acw" and level in ("L2", "L3")
    gpu_attack = "auto" if attack in ("T2.2", "T2.3", "T3.1") else None
    clean = f"{method}/{level}"
    marked = ((f"{clean}/watermark",) if clean_needs else ()) + tuple(after)
    clean_metrics = (f"{clean}/metrics",) if clean_needs else ()
    return [
        Step(
            f"{prefix}/attack",
            owner,
            "attack",
            test,
            jobs=4,
            needs=marked,
            gpu=gpu_attack,
            acw=acw,
        ),  # fmt: skip
        Step(
            f"{prefix}/execute",
            owner,
            "execute",
            (*test, *image, "execution.sources=[attacked]"),
            jobs=2,
            needs=(f"{prefix}/attack",),
            acw=acw,
        ),  # fmt: skip
        Step(
            f"{prefix}/detect",
            owner,
            "detect",
            test,
            jobs=DETECT_JOBS.get(method, 2),
            needs=(f"{prefix}/attack",),
            acw=acw,
        ),  # fmt: skip
        Step(
            f"{prefix}/metrics",
            owner,
            "metrics",
            (*test, "detection.threshold_levels=[L1,L2]"),
            needs=(f"{prefix}/execute", f"{prefix}/detect", *clean_metrics),
            acw=acw,
        ),  # fmt: skip
    ]


def p7a_steps(method: str, wmb: str) -> list[Step]:
    """Returns the P7.a steps (ADR-018 §5): T1.6 and T2.5 on L1 and L2 test, Python only.

    All the points of the two attacks run.

    On L1 there is no dependency on the steps without an attack (done outside the chains, M10); on
    L2 on those of the chains (:func:`test_phase`). The ACW steps have ``acw=True`` also on L1 (the
    detection uses Sourcery: they start only with ``--with-acw``); for ACW also the reduced variant
    :data:`P7A_REDUCED` (chains ``acw/<level>/<attack>-reduced``).

    The cells of the reduced variant are a subset of those of the complete one: same
    ``attack_params_hash``, so same artifacts and same work folders of the worker. So that the two
    variants never write the same cells together, the attack of the complete variant depends on the
    metrics of the reduced one: the complete variant starts only when the reduced one is done (and
    redoes only the missing points). Launching the complete variant therefore means giving
    ``--only`` for both.

    Args:
        method: Name of the method (one of :data:`P7A_METHODS`).
        wmb: Data folder on the cluster (``$WMB``).

    Returns:
        The steps.

    Raises:
        ValueError: If the method is not a P7.a method.
    """
    if method not in P7A_METHODS:
        raise ValueError(f"P7.a: {method} is not among {P7A_METHODS}")
    is_acw = method == "acw"
    steps: list[Step] = []
    for level in P7A_LEVELS:
        for attack in P7A_ATTACKS:
            common: dict[str, Any] = {"languages": "[python]", "clean_needs": level != "L1",
                                      "acw": is_acw}  # fmt: skip
            after: tuple[str, ...] = ()
            if is_acw:
                reduced = attack_steps(method, attack, level, wmb, P7A_REDUCED[attack],
                                       suffix="-reduced", **common)  # fmt: skip
                steps += reduced
                after = (reduced[-1].key,)  # metrics of the reduced variant
            steps += attack_steps(method, attack, level, wmb, after=after, **common)
    return steps


def sweet_steps(wmb: str) -> list[Step]:
    """Returns the steps that bring SWEET level with the other methods, in the mandatory order.

    The D31 extension uses the ``local`` points of ``configs/hpo/sweet.yaml``; the negative control
    of T2.2(b) (D34) reuses the rewritten baseline of ``base/L1/T2.2/control_attack``.

    Args:
        wmb: Data folder on the cluster (``$WMB``).

    Returns:
        The steps.
    """
    o, langs = "simone", LANGS["sweet"]
    sweep = ("hpo.grid=sweet",)
    dev = {lv: ("methods=[sweet]", f"levels=[{lv}]", "splits=[dev]", f"languages={langs}")
           for lv in ("L1", "L2")}  # fmt: skip
    final = ("methods=[sweet]", "levels=[L1,L2]", "splits=[dev]", f"languages={langs}")
    steps: list[Step] = []
    for lv in ("L1", "L2"):  # D31 extension (``local`` points of configs/hpo/sweet.yaml)
        p = f"sweet/d31/{lv}"
        steps += [
            Step(f"{p}/watermark", o, "watermark", (*sweep, *dev[lv]), jobs=6, gpu="a100"),
            Step(
                f"{p}/execute",
                o,
                "execute",
                (*sweep, *dev[lv], "execution.sources=[llm_watermarked]"),
                jobs=2,
                needs=(f"{p}/watermark",),
            ),  # fmt: skip
            Step(f"{p}/detect", o, "detect", (*sweep, *dev[lv]), jobs=2, needs=(f"{p}/watermark",)),
        ]
    steps += [
        Step(
            "sweet/d31/calibrate",
            o,
            "calibrate",
            (*sweep, *final),
            needs=("sweet/d31/L1/detect", "sweet/d31/L2/detect"),
        ),  # fmt: skip
        Step(
            "sweet/d31/tune",
            o,
            "tune",
            (*final, "force=true"),
            once=True,
            needs=("sweet/d31/calibrate", "sweet/d31/L1/execute", "sweet/d31/L2/execute"),
        ),
        Step(
            "sweet/freeze",
            o,
            "freeze",
            ("methods=[sweet]", f"languages={langs}"),
            needs=("sweet/d31/tune",),
        ),  # fmt: skip
    ]
    frozen = ("sweet/freeze",)
    steps += test_phase("sweet", "L1", wmb, after=frozen)
    for attack in SWEET_ATTACKS:
        steps += attack_steps("sweet", attack, "L1", wmb)
    # negative control of T2.2(b) (D34): the rewritten baseline already exists (control_attack all)
    t22 = _test("sweet", "L1", "[T2.2]")
    steps += [
        Step(
            "sweet/L1/T2.2/control_detect",
            o,
            "detect_attack_control",
            t22,
            jobs=2,
            needs=(*frozen, "base/L1/T2.2/control_attack"),
        ),  # fmt: skip
        Step(
            "sweet/L1/T2.2/control_metrics",
            o,
            "metrics_attack_control",
            (*t22, "detection.threshold_levels=[L1,L2]"),
            needs=("sweet/L1/T2.2/control_detect", "sweet/L1/T2.2/metrics"),
        ),  # fmt: skip
    ]
    steps += t3_1_steps("sweet", wmb, after=frozen)
    steps += m12_steps("sweet", after=("sweet/L1/metrics",))
    for level in ("L2", "L3"):
        steps += test_phase("sweet", level, wmb, after=frozen)
    return steps


def t3_1_steps(
    method: str, wmb: str, after: Sequence[str], dev: bool = True, gpu: str | None = "auto"
) -> list[Step]:
    """Returns the steps of T3.1 with the second key (ADR-014 §3).

    The order is that of ``submit_attacks_l1.sh``.

    Args:
        method: Name of the method (a key of :data:`METHOD_OWNER`).
        wmb: Data folder on the cluster (``$WMB``).
        after: Steps the first step depends on.
        dev: ``False`` for no steps on dev and no k2 freeze (post-hoc, P6: done before the freeze by
            ``scripts/run_p6.sh``).
        gpu: GPU of the re-marking; ``None`` runs it on CPU (post-hoc).

    Returns:
        The steps.
    """
    o, langs, p = METHOD_OWNER[method], LANGS[method], f"{method}/L1/T3.1"
    k2 = (f"methods=[{method}]", f"languages={langs}", "attacks=[]")
    test = _test(method, "L1", "[T3.1]")
    frozen_k2 = (f"{p}/k2_freeze",) if dev else tuple(after)
    steps = [
        Step(
            f"{p}/k2_detect_dev",
            o,
            "detect_k2",
            ("levels=[L1,L2]", "splits=[dev]", *k2),
            jobs=2,
            needs=tuple(after),
        ),  # fmt: skip
        Step(
            f"{p}/k2_calibrate",
            o,
            "calibrate_k2",
            ("levels=[L1,L2]", *k2),
            needs=(f"{p}/k2_detect_dev",),
        ),  # fmt: skip
        Step(
            f"{p}/k2_freeze", o, "freeze_k2", ("levels=[L1,L2]", *k2), needs=(f"{p}/k2_calibrate",)
        ),
        Step(
            f"{p}/k2_detect_test",
            o,
            "detect_k2",
            ("levels=[L1]", "splits=[test]", *k2),
            jobs=2,
            needs=(*frozen_k2, f"{method}/L1/watermark"),
        ),  # fmt: skip
        Step(
            f"{p}/attack",
            o,
            "attack",
            test,
            jobs=4,
            gpu=gpu,
            needs=(*frozen_k2, f"{method}/L1/watermark"),
        ),  # fmt: skip
        Step(
            f"{p}/execute",
            o,
            "execute",
            (*test, "execution.sources=[attacked]"),
            jobs=2,
            needs=(f"{p}/attack",),
        ),  # fmt: skip
        Step(f"{p}/detect", o, "detect", test, jobs=2, needs=(f"{p}/attack",)),
        Step(f"{p}/k2_detect", o, "detect_k2", test, jobs=2, needs=(f"{p}/attack",)),
        Step(
            f"{p}/metrics",
            o,
            "metrics",
            (*test, "detection.threshold_levels=[L1,L2]"),
            needs=(f"{p}/execute", f"{p}/detect", f"{method}/L1/metrics"),
        ),  # fmt: skip
        Step(
            f"{p}/k2_metrics",
            o,
            "metrics_remark",
            (*test, "detection.threshold_levels=[L1,L2]"),
            needs=(f"{p}/metrics", f"{p}/k2_detect", f"{p}/k2_detect_test"),
        ),  # fmt: skip
    ]
    return steps if dev else steps[3:]


def m12_steps(
    method: str, after: Sequence[str], sources: str = "[llm_baseline,llm_watermarked,baseline_twin]"
) -> list[Step]:
    """Returns the imperceptibility steps (M12, ADR-015) on L1 test.

    Args:
        method: Name of the method (a key of :data:`METHOD_OWNER`).
        after: Steps everything depends on.
        sources: Hydra list of the perplexity sources (post-hoc methods: without the twin).

    Returns:
        The steps.
    """
    o, p = METHOD_OWNER[method], f"{method}/M12"
    test = _test(method, "L1")
    return [
        Step(
            f"{p}/perplexity",
            o,
            "perplexity",
            (*test, f"execution.sources={sources}"),
            jobs=2,
            gpu="auto",
            needs=tuple(after),
        ),  # fmt: skip
        Step(f"{p}/logreg", o, "adversarial_logreg", test, needs=tuple(after)),
        Step(f"{p}/unixcoder", o, "adversarial_unixcoder", test, gpu="auto", needs=tuple(after)),
        Step(
            f"{p}/metrics",
            o,
            "metrics_imperceptibility",
            test,
            needs=(f"{p}/perplexity", f"{p}/logreg", f"{p}/unixcoder"),
        ),  # fmt: skip
    ]


def k_curve_steps(method: str, wmb: str) -> list[Step]:
    """Returns the steps of T2.4 in k (ADR-014 §2.3) on ClassEval (L3) and on CodeNet (L2 test)."""
    steps: list[Step] = []
    for level in ("L2", "L3"):
        steps += attack_steps(method, "T2.4k", level, wmb)
    return steps


def posthoc_steps(method: str, wmb: str) -> list[Step]:
    """Returns the test steps of a post-hoc method (P6, ``PIPELINE_metodo.md`` v1.3.16).

    Phase 0 on L1, L2 and ClassEval, attacks per level (:data:`POSTHOC_ATTACKS`, points of
    :data:`POSTHOC_POINTS`), negative control of T2.2(b), T3.1 on CPU and imperceptibility on L1. No
    step on dev and no freeze.

    Args:
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
        wmb: Data folder on the cluster (``$WMB``).

    Returns:
        The steps.
    """
    o = METHOD_OWNER[method]
    steps: list[Step] = []
    for level, attacks in POSTHOC_ATTACKS.items():
        steps += test_phase(method, level, wmb)
        for attack in attacks:
            points = POSTHOC_POINTS.get(level, {}).get(attack, ())
            steps += attack_steps(method, attack, level, wmb, points)
    t22 = _test(method, "L1", "[T2.2]")
    steps += [
        Step(
            f"{method}/L1/T2.2/control_detect",
            o,
            "detect_attack_control",
            t22,
            jobs=2,
            needs=("base/L1/T2.2/control_attack", f"{method}/L1/metrics"),
        ),  # fmt: skip
        Step(
            f"{method}/L1/T2.2/control_metrics",
            o,
            "metrics_attack_control",
            (*t22, "detection.threshold_levels=[L1,L2]"),
            needs=(f"{method}/L1/T2.2/control_detect", f"{method}/L1/T2.2/metrics"),
        ),  # fmt: skip
    ]
    steps += t3_1_steps(method, wmb, after=(f"{method}/L1/metrics",), dev=False, gpu=None)
    steps += m12_steps(method, after=(f"{method}/L1/metrics",),
                       sources="[llm_baseline,llm_watermarked]")  # fmt: skip
    return steps


def all_steps(wmb: str) -> list[Step]:
    """Returns all the steps, in priority order (SWEET first on the GPUs).

    The P7.a steps come last and are launched only with ``--only``.

    Args:
        wmb: Data folder on the cluster (``$WMB``).

    Returns:
        The steps.

    Raises:
        ValueError: If two steps have the same key or a dependency is unknown.
    """
    steps = sweet_steps(wmb) + k_curve_steps("sweet", wmb) + baseline_steps(wmb)
    for method in ("promptmark", "stone", "mcgmark", "acw"):
        for level in ("L2", "L3"):
            steps += test_phase(method, level, wmb)
        steps += k_curve_steps(method, wmb)
    for method in POSTHOC:
        steps += posthoc_steps(method, wmb)
    for method in P7A_METHODS:  # P7.a: at the end, launched only with --only
        steps += p7a_steps(method, wmb)
    keys = [s.key for s in steps]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"duplicate steps: {duplicates}")
    missing = sorted({n for s in steps for n in s.needs} - set(keys))
    if missing:
        raise ValueError(f"unknown dependencies: {missing}")
    return steps


def artifact_done(base: Sequence[str]) -> DoneCheck:
    """Returns the completion check on the artifacts.

    A step is done if all the outputs of its cells exist.

    The check returns ``None`` if the cells cannot be planned yet (for example a method not frozen).

    Args:
        base: Common overrides (paths of the cluster or of the smoke test).

    Returns:
        The check.
    """
    from bench.config.builder import load_experiment
    from bench.domain.errors import BenchError
    from bench.pipeline.stage import CellPlanner
    from bench.registry import STAGES
    from bench.store.artifact_store import ArtifactStore

    def done(step: Step) -> bool | None:
        """Tells whether all the outputs of the cells of a step exist.

        ``None`` if the step cannot be planned yet.
        """
        import bench.pipeline.stages  # noqa: F401  (popola STAGES)

        try:
            cfg = load_experiment([*base, f"stage={step.stage}", *step.overrides])
            stage_cls = STAGES.get(step.stage)
            stage = stage_cls.create(cfg)
            store = ArtifactStore(cfg.paths.artifacts)
            for cell in CellPlanner(cfg).cells_for(stage_cls):
                if not all(store.exists(ref) for ref in stage.outputs(cell)):
                    return False
        except BenchError as exc:
            logger.info("%s: not plannable yet: %s", step.key, exc)
            return None
        return True

    return done


class Slurm(Protocol):
    """Interface to SLURM (replaceable in the tests)."""

    def active(self, job_ids: Iterable[str]) -> dict[str, tuple[str, str]]:
        """Returns the active jobs among those given: ID → (state, reason)."""
        ...

    def final(self, job_ids: Iterable[str]) -> dict[str, str]:
        """Returns the final state (``sacct``) of the jobs given."""
        ...

    def queued(self) -> int:
        """Returns the number of jobs of the user queued or running."""
        ...

    def pending_on(self, partition: str) -> int:
        """Returns the number of pending jobs on a partition (all the users)."""
        ...

    def cancel(self, job_ids: Iterable[str]) -> None: ...

    def submit(
        self, step: Step, n_jobs: int, after: Sequence[str], gpu: str | None, extra: Sequence[str]
    ) -> list[str]: ...  # fmt: skip


def _run(
    cmd: Sequence[str], env: dict[str, str] | None = None, timeout: float = QUERY_TIMEOUT_S
) -> str:
    """Runs a SLURM command with stdin closed (no wait on the terminal).

    Args:
        cmd: Command and arguments.
        env: Environment of the command; that of the process if ``None``.
        timeout: Time limit in seconds.

    Returns:
        The standard output.

    Raises:
        RuntimeError: If the exit code is not zero or the time expired.
    """
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True, check=False, env=env,
                             timeout=timeout, stdin=subprocess.DEVNULL)  # fmt: skip
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{' '.join(cmd[:2])}: no answer after {timeout:g} s") from None
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: exit {out.returncode}: {out.stderr.strip()[-800:]}")
    return out.stdout


class RealSlurm:
    """``squeue``, ``sacct``, ``scancel`` and ``bench submit``."""

    def active(self, job_ids: Iterable[str]) -> dict[str, tuple[str, str]]:
        """Returns the active jobs among those given: ID → (state, reason).

        A job that ended long ago leaves the memory of the controller: with a single ID ``squeue``
        answers "Invalid job id specified" instead of an empty list, which is read as no active job.
        """
        ids = [j for j in job_ids if j]
        if not ids:
            return {}
        try:
            out = _run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T|%r"])
        except RuntimeError as exc:
            if "Invalid job id" in str(exc):
                return {}
            raise
        found: dict[str, tuple[str, str]] = {}
        for line in out.splitlines():
            job, state, reason = [*line.split("|"), "", ""][:3]
            found[job.strip()] = (state.strip(), reason.strip())
        return found

    def final(self, job_ids: Iterable[str]) -> dict[str, str]:
        """Returns the final state (``sacct``) of the jobs given."""
        ids = [j for j in job_ids if j]
        if not ids:
            return {}
        out = _run(["sacct", "-n", "-P", "-X", "-j", ",".join(ids), "-o", "JobID,State"])
        found = {}
        for line in out.splitlines():
            job, _, state = line.partition("|")
            found[job.strip()] = state.split()[0] if state.strip() else "UNKNOWN"
        return found

    def queued(self) -> int:
        """Returns the number of jobs of the user queued or running."""
        return len(_run(["squeue", "-h", "-u", os.environ.get("USER", "")]).splitlines())

    def pending_on(self, partition: str) -> int:
        """Returns the number of pending jobs on a partition (all the users)."""
        return len(_run(["squeue", "-h", "-p", partition, "-t", "PD"]).splitlines())

    def cancel(self, job_ids: Iterable[str]) -> None:
        """Cancels the jobs given."""
        ids = [j for j in job_ids if j]
        if ids:
            _run(["scancel", *ids])

    def submit(self, step: Step, n_jobs: int, after: Sequence[str], gpu: str | None,
               extra: Sequence[str]) -> list[str]:  # fmt: skip
        """Submits a step with ``bench submit`` and returns the IDs of the jobs.

        Args:
            step: Step to submit, with stage and overrides.
            n_jobs: Number of parallel jobs.
            after: Jobs that must end successfully first (``--after-ok``).
            gpu: GPU type passed in ``WMB_GPU``, if any.
            extra: Additional overrides.

        Returns:
            The IDs of the submitted jobs.

        Raises:
            SubmitTimeout: If ``bench submit`` does not answer in time.
            RuntimeError: If ``bench submit`` fails.
        """
        cmd = ["bench", "submit", "--jobs", str(n_jobs), "--allow-concurrent"]
        if after:
            cmd += ["--after", ":".join(after), "--after-ok"]
        cmd += [f"stage={step.stage}", *step.overrides, *extra]
        env = dict(os.environ)
        if gpu:
            env["WMB_GPU"] = gpu
        try:
            out = _run(cmd, env, timeout=SUBMIT_TIMEOUT_S)
        except RuntimeError as exc:
            if "no answer after" in str(exc):
                raise SubmitTimeout(
                    f"{step.key}: {exc}; jobs may have been submitted without being recorded: "
                    "check squeue before restarting the loop"
                ) from None
            raise
        return re.findall(r"^SLURM job (\S+) ", out, flags=re.M)


@dataclass
class StepState:
    """Saved state of a step (``<folder>/state_<owner>__<runner>.json``).

    Attributes:
        jobs: IDs of the jobs of the current submission.
        gpu: GPU type chosen for the step, kept across attempts.
        attempts: Submissions counted so far.
        succeeded: Whether a submission ended successfully (``once`` steps).
        history: Log of submissions, endings and resets.
    """

    jobs: list[str] = field(default_factory=list)
    gpu: str | None = None
    attempts: int = 0
    succeeded: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


def load_state(path: Path) -> dict[str, StepState]:
    """Returns the saved states of the steps, empty if the file does not exist."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: StepState(**v) for k, v in data.items()}


def save_state(path: Path, state: dict[str, StepState]) -> None:
    """Writes the states of the steps atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: v.__dict__ for k, v in state.items()}, indent=1), "utf-8")
    os.replace(tmp, path)


@dataclass
class Report:
    """Outcome of a step after a round.

    Attributes:
        key: Key of the step (``<chain>/<step>``).
        owner: Owner of the step (``ivan`` or ``simone``).
        status: DONE, RUNNING, PENDING, SUBMITTED, READY, WAITING, BLOCKED, FAILED, DEP_FAILED, HELD
            or TODO (BLOCKED = not plannable yet; DEP_FAILED = depends on a FAILED step).
        detail: Explanation shown next to the status.
    """

    key: str
    owner: str
    status: str
    detail: str = ""


class Chains:
    """Advances the chains of an owner (one round of ``run``).

    Attributes:
        steps: All the steps (``all_steps``).
        runner: Account that launches; every account has its own state file per owner, so two
            accounts can advance chains of the same owner (with disjoint ``--only``).
        skip: Check that marks steps as already done (smoke test), if any.
        by_key: Steps indexed by key, to resolve the dependencies.
        done: Completion check on the artifacts.
        slurm: Interface to SLURM (``RealSlurm`` or a fake in the tests).
        state_dir: Folder of the state files.
        extra: Additional overrides for every submission (smoke test: paths of the separate folder).
        with_acw: Whether the ACW steps on new data are launched too.
    """

    def __init__(self, steps: Sequence[Step], done: DoneCheck, slurm: Slurm, state_dir: Path,
                 extra: Sequence[str] = (), with_acw: bool = False,
                 skip: Callable[[Step], bool] | None = None,
                 runner: str | None = None) -> None:  # fmt: skip
        """Initializes the chains.

        Args:
            steps: All the steps (``all_steps``).
            done: Completion check on the artifacts.
            slurm: Interface to SLURM (``RealSlurm`` or a fake in the tests).
            state_dir: Folder of the state files.
            extra: Additional overrides for every submission (smoke test: paths of the separate
                folder).
            with_acw: Whether the ACW steps on new data are launched too.
            skip: Check that marks steps as already done (smoke test), if any.
            runner: Account that launches; ``$USER`` if ``None``.
        """
        self.steps = list(steps)
        self.runner = re.sub(r"[^A-Za-z0-9_.-]", "_", runner or os.environ.get("USER", "") or "me")
        self.skip = skip
        self.by_key = {s.key: s for s in steps}
        self.done = done
        self.slurm = slurm
        self.state_dir = state_dir
        self.extra = tuple(extra)
        self.with_acw = with_acw
        self._done: dict[str, bool | None] = {}
        self._others: dict[str, StepState] = {}  # states of the other accounts (current round)
        self._dead: dict[str, bool] = {}  # failed dependencies (memory within one step)

    def state_path(self, owner: str) -> Path:
        """Returns the state file of an owner for the account that launches."""
        return self.state_dir / f"state_{owner}__{self.runner}.json"

    def is_done(self, step: Step, state: dict[str, StepState]) -> bool | None:
        """Tells whether a step is done, with a cache per round.

        Steps skipped by ``skip`` are done (smoke test); ``once`` steps are done when a submission
        succeeded; the others ask the completion check (``None``: not plannable yet).
        """
        if step.key not in self._done:
            if self.skip is not None and self.skip(step):  # smoke test: steps already "done"
                self._done[step.key] = True
            elif step.once:
                st = state.get(step.key)
                self._done[step.key] = bool(st and st.succeeded)
            else:
                self._done[step.key] = self.done(step)
        return self._done[step.key]

    def _all_state(self, exclude: Path | None = None) -> dict[str, StepState]:
        """Returns the states of all the accounts merged by step.

        All the ``state_*.json`` files are read, also those without an account of the first format:
        jobs and history of all, success if one succeeded.

        Args:
            exclude: State file to leave out, if any.

        Returns:
            The merged states.
        """
        merged: dict[str, StepState] = {}
        for path in sorted(self.state_dir.glob("state_*.json")):
            if exclude is not None and path == exclude:
                continue
            for key, st in load_state(path).items():
                if key not in merged:
                    merged[key] = StepState(list(st.jobs), st.gpu, st.attempts, st.succeeded,
                                            list(st.history))  # fmt: skip
                    continue
                m = merged[key]
                m.jobs += [j for j in st.jobs if j not in m.jobs]
                m.gpu = m.gpu or st.gpu
                m.attempts = max(m.attempts, st.attempts)
                m.succeeded = m.succeeded or st.succeeded
                m.history += st.history
        return merged

    def _refresh(self, step: Step, st: StepState) -> tuple[str, str]:
        """Updates the registered jobs of the step and returns their state.

        The state is ACTIVE, FAILED, ENDED or NONE.

        A job that never started because of ``DependencyNeverSatisfied`` is cancelled and its
        attempt is given back (the failure is upstream).
        """
        if not st.jobs:
            return "NONE", ""
        active = self.slurm.active(st.jobs)
        never = [j for j, (_, reason) in active.items() if "DependencyNeverSatisfied" in reason]
        if never:
            self.slurm.cancel(active)
            # the job never started: the attempt is given back (upstream failure)
            st.attempts = max(0, st.attempts - 1)
            st.history.append({"at": _now(), "jobs": st.jobs, "end": "DependencyNeverSatisfied",
                               "attempt_refunded": True})  # fmt: skip
            st.jobs = []
            return "FAILED", "a previous step failed (DependencyNeverSatisfied): cancelled"
        if active:
            states = sorted({s for s, _ in active.values()})
            return "ACTIVE", ",".join(states)
        final = self.slurm.final(st.jobs)
        bad = sorted({s for s in final.values() if s.split()[0] in FAILED})
        st.history.append({"at": _now(), "jobs": st.jobs, "end": bad or ["COMPLETED"]})
        if step.once and not bad:
            st.succeeded = True
            self._done[step.key] = True
        st.jobs = []
        return ("FAILED", ",".join(bad)) if bad else ("ENDED", "")

    def run(self, owner: str, dry_run: bool = False, only: Sequence[str] = ()) -> list[Report]:
        """Runs one round: updates the state, cancels the impossible waits, submits the ready steps.

        The state is saved even if the round stops (a SLURM command in error or timed out): the jobs
        already submitted stay in the state, so the next round does not submit them again.

        Args:
            owner: Owner whose steps are advanced.
            dry_run: Whether to only report, without submitting or saving.
            only: Only the steps whose key starts with one of these prefixes (for example
                ``promptmark/``), to split the chains of an owner between two accounts without
                overlaps.

        Returns:
            One report per step considered.
        """
        path = self.state_path(owner)
        state = load_state(path)
        self._others = self._all_state(exclude=path)
        everyone = {**self._others, **state}
        free = MAX_JOBS - self.slurm.queued()
        reports: list[Report] = []
        try:
            for step in self.steps:
                if step.owner != owner or (only and not step.key.startswith(tuple(only))):
                    continue
                st = state.setdefault(step.key, StepState())
                self._dead = {}
                reports.append(self._advance(step, st, everyone, free, dry_run))
                if reports[-1].status == "SUBMITTED":
                    free -= len(st.jobs)
                if st.jobs or step.key not in everyone:  # jobs of the other account stay visible
                    everyone[step.key] = st
        finally:
            if not dry_run:
                save_state(path, state)
        return reports

    def _is_dead(self, key: str, everyone: dict[str, StepState]) -> bool:
        """Tells whether a step is ``FAILED`` or depends, even indirectly, on such a step.

        ``FAILED`` means not done, attempts exhausted and no active job: the step will not finish
        without a ``reset``. The result is cached for the current step; the cache is set to
        ``False`` first, which also protects against cycles.
        """
        if key not in self._dead:
            self._dead[key] = False  # no cycle in the dependencies; it protects anyway
            step = self.by_key[key]
            st = everyone.get(key, StepState())
            other = self._others.get(key)
            alive = bool(self.is_done(step, everyone)) or any(
                s is not None and s.jobs and self.slurm.active(s.jobs) for s in (st, other)
            )
            if alive:
                dead = False
            elif st.attempts >= MAX_ATTEMPTS:
                dead = True
            else:
                dead = any(self._is_dead(need, everyone) for need in step.needs)
            self._dead[key] = dead
        return self._dead[key]

    def _failed_need(self, step: Step, everyone: dict[str, StepState]) -> str | None:
        """Returns the first unfinished dependency that will not finish, or ``None``.

        See :meth:`_is_dead`.
        """
        return next((n for n in step.needs if self._is_dead(n, everyone)), None)

    def _cancel_behind_failure(
        self, step: Step, st: StepState, everyone: dict[str, StepState]
    ) -> Report | None:
        """Cancels jobs that all wait (afterok) for a dependency that will never start.

        They are cancelled at once, without waiting for SLURM to mark them
        ``DependencyNeverSatisfied`` and without counting the attempt.

        Returns:
            A ``DEP_FAILED`` report, or ``None`` if no dependency failed.
        """
        failed = self._failed_need(step, everyone)
        if failed is None:
            return None
        self.slurm.cancel(st.jobs)
        st.attempts = max(0, st.attempts - 1)
        st.history.append({"at": _now(), "jobs": st.jobs, "end": f"cancelled: {failed} FAILED",
                           "attempt_refunded": True})  # fmt: skip
        st.jobs = []
        return Report(step.key, step.owner, "DEP_FAILED",
                      f"needs {failed}, which FAILED: pending jobs cancelled")  # fmt: skip

    def _advance(  # noqa: PLR0911, PLR0912 - un esito per stato del passo
        self, step: Step, st: StepState, everyone: dict[str, StepState], free: int, dry_run: bool
    ) -> Report:
        """Advances one step and returns its report (one outcome per state of the step).

        Attempts are counted at submission. A GPU chosen in an earlier attempt, also by another
        account, is kept.
        """
        if step.acw and not self.with_acw:
            return Report(step.key, step.owner, "HELD", "ACW on new data: needs --with-acw")
        job_state, info = self._refresh(step, st) if not dry_run else ("NONE", "")
        if job_state == "ACTIVE":
            cancelled = (
                self._cancel_behind_failure(step, st, everyone) if info == "PENDING" else None
            )
            return cancelled or Report(step.key, step.owner, "RUNNING", info)
        other = self._others.get(step.key)
        if other is not None and other.jobs and self.slurm.active(other.jobs):
            return Report(step.key, step.owner, "RUNNING", "jobs of another account")
        done = self.is_done(step, everyone)
        if done:
            return Report(step.key, step.owner, "DONE")
        if st.attempts >= MAX_ATTEMPTS:  # attempts are counted at submission
            last = st.history[-1] if st.history else "-"
            return Report(step.key, step.owner, "FAILED", f"{st.attempts} attempts; last: {last}")
        wait: list[str] = []
        for need in step.needs:
            if self.is_done(self.by_key[need], everyone):
                continue
            jobs = list(self.slurm.active(everyone.get(need, StepState()).jobs))
            if not jobs:
                if self._is_dead(need, everyone):
                    return Report(step.key, step.owner, "DEP_FAILED",
                                  f"needs {need}, which FAILED: not submitted")  # fmt: skip
                return Report(step.key, step.owner, "WAITING", f"needs {need}")
            wait += jobs
        if done is None and not wait:
            return Report(step.key, step.owner, "BLOCKED", "cannot be planned yet")
        if done is None:
            return Report(step.key, step.owner, "WAITING", "planned after its dependencies")
        if free < 1:
            return Report(step.key, step.owner, "READY", "no free slot")
        if dry_run:
            return Report(
                step.key, step.owner, "READY", f"would submit {min(step.jobs, free)} job(s)"
            )
        merged = everyone.get(step.key)
        gpu = st.gpu or (merged.gpu if merged is not None else None) or self._gpu(step)
        jobs = self.slurm.submit(step, min(step.jobs, free), wait, gpu, self.extra)
        st.jobs, st.gpu, st.attempts = jobs, gpu, st.attempts + 1
        st.history.append({"at": _now(), "submitted": jobs, "gpu": gpu, "after": wait})
        return Report(step.key, step.owner, "SUBMITTED", f"{jobs} gpu={gpu} after={wait}")

    def _gpu(self, step: Step) -> str | None:
        """Returns the GPU of a step.

        For ``auto`` the H100 (aiq) if it has fewer pending jobs than gpuq, otherwise the A100.
        """
        if step.gpu == "auto":
            return (
                "h100" if self.slurm.pending_on("aiq") < self.slurm.pending_on("gpuq") else "a100"
            )
        return step.gpu

    def status(self) -> list[Report]:
        """Returns the state of all the chains (both owners) without submitting anything.

        A step is HELD only if it never started: when submitted by a loop with ``--with-acw``, its
        real state (queued, running, failed) shows in ``status`` also without the option.
        """
        everyone = self._all_state()
        self._others = {}
        reports = []
        for step in self.steps:
            self._dead = {}
            st = everyone.get(step.key, StepState())
            active = self.slurm.active(st.jobs) if st.jobs else {}
            never_sent = not st.jobs and not st.history
            if step.acw and not self.with_acw and never_sent and not self.is_done(step, everyone):
                reports.append(Report(step.key, step.owner, "HELD", "needs --with-acw"))
            elif active:
                states = sorted({s for s, _ in active.values()})
                reports.append(Report(step.key, step.owner, "RUNNING" if "RUNNING" in states
                                      else "PENDING", ",".join(states)))  # fmt: skip
            elif self.is_done(step, everyone):
                reports.append(Report(step.key, step.owner, "DONE"))
            elif st.attempts >= MAX_ATTEMPTS:
                reports.append(Report(step.key, step.owner, "FAILED", f"{st.attempts} attempts"))
            elif (failed := self._failed_need(step, everyone)) is not None:
                reports.append(Report(step.key, step.owner, "DEP_FAILED", f"needs {failed}"))
            elif (
                st.history
                and st.history[-1].get("end") not in (None, ["COMPLETED"])
                and not st.history[-1].get("attempt_refunded")
            ):
                reports.append(Report(step.key, step.owner, "FAILED", str(st.history[-1]["end"])))
            else:
                reports.append(Report(step.key, step.owner, "TODO"))
        return reports

    def reset(self, owner: str, prefixes: Sequence[str], reason: str) -> list[str]:
        """Resets the attempts of the steps of the owner that start with one of the prefixes.

        To be used after removing the cause of the failures (for example an expired token); the
        history stays, with a ``reset`` line. Steps with active jobs are refused.

        Args:
            owner: Owner of the steps (``ivan`` or ``simone``).
            prefixes: Prefixes of the step keys to reset.
            reason: Reason recorded in the history.

        Returns:
            The keys of the steps reset.

        Raises:
            RuntimeError: If a chosen step has active jobs.
        """
        path = self.state_path(owner)
        state = load_state(path)
        chosen = [k for k in state if k.startswith(tuple(prefixes))]
        busy = [k for k in chosen if state[k].jobs and self.slurm.active(state[k].jobs)]
        if busy:
            raise RuntimeError(f"steps with active jobs, not reset: {busy}")
        for key in chosen:
            st = state[key]
            st.history.append({"at": _now(), "reset": {"attempts": st.attempts, "reason": reason}})
            st.attempts, st.jobs = 0, []
        save_state(path, state)
        return chosen


def _now() -> str:
    """Returns the current UTC time in ISO format, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")
