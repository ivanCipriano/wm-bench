"""Steps of P8 (message length, ADR-020), reconstructed from the P8 logs (read only).

The driver of P8 (``scripts/run_p8.sh``, named in the docstring of ``scripts/p8_freeze.py``) is not
in the repository. These steps rebuild its ``bench submit`` commands from the logs
``docs/milestone_logs/P8_*.txt`` and from ADR-020; every step says where its arguments come from
(``SOURCES``). Phase 170 of ``scripts/run/`` submits them one at a time through
``scripts/run/130_posthoc_test/chain_steps.py`` (family ``p8``). The reconstruction is checked
on the cluster: the planned cells must be among the cells of the ``p8test:`` and ``grid:`` blocks
of the planning of R4, with the same ``config_hash``, and must be complete in the store.

Step keys (without the method):

- ``check/watermark``, ``check/detect`` (only ``multimark_m24``, phase 1): L1 test with the two
  configurations of P6 (``B_names`` e52b040770df, ``D_names`` 3fed1f1c1e24);
- ``dev/watermark``, ``dev/detect``, ``dev/calibrate`` (phase 2a): L1+L2 dev of the configurations
  of the campaign;
- ``L12/<stage>`` and ``L3/<stage>`` with ``<stage>`` = ``watermark``, ``execute``, ``detect``,
  ``metrics`` (phase 3): clean test, L3 on ClassEval;
- ``L12/attacks/<stage>`` and ``L3/attacks/<stage>`` with ``<stage>`` = ``attack``, ``execute``,
  ``detect``, ``metrics`` (phase 4): the eight points of ADR-020 §8 on L1+L2, three on L3.

The freeze (phase 2b, ``scripts/p8_freeze.py``) and the reports are not ``bench submit`` steps:
``scripts/run/170_p8/run.sh`` runs them.

Attributes:
    P8_METHODS: Methods of P8, by message length.
    M24_CAMPAIGN: ``hpo.points`` of ``multimark_m24`` in the campaign (``B_nonames``,
        ``D_nonames``): at 24 bits the configurations with names are those of P6.
    M24_CHECK: ``hpo.points`` of the 24-bit check of phase 1 (``B_names``, ``D_names``).
    POINTS_L12: Points of the attacks on L1+L2 (ADR-020 §8; hashes of ``bench.chains``).
    POINTS_L3: Points of the attacks on L3.
    FINAL: Override of the metrics steps: the final L1+L2 thresholds (ADR-020 §6), as the
        chains of P6. The folder of the metrics depends on the levels of the thresholds, so
        without it the metrics of L3 would be looked for under the L3 thresholds.
    SOURCES: Log or document that gives the arguments of each group of steps.
"""

from __future__ import annotations

from collections.abc import Sequence

P8_METHODS = tuple(f"multimark_m{m}" for m in (4, 8, 12, 16, 20, 24))
M24_CAMPAIGN = ("ebeb5a0753cd", "21aaf172f06d")
M24_CHECK = ("e52b040770df", "3fed1f1c1e24")
POINTS_L12 = {
    "T1.4": ("23f6be2801c3", "e2770ff72bae"),  # natural r = 1.0; random r = 0.5
    "T1.5": ("705d07d343b2",),  # k = 5
    "T1.6": ("9ad68973c317",),  # convert
    "T2.1": ("f39d410e0723",),  # b = all
    "T2.4": ("214ddb2cb794",),  # p = 0.5
    "T2.5": ("9528392ed687",),  # n = 2, position = around
    "T4.1": ("fe396d74371a",),  # rename = true
}
POINTS_L3 = {
    "T1.4": ("23f6be2801c3",),  # natural r = 1.0
    "T1.6": ("9ad68973c317",),  # convert
    "T2.5": ("9528392ed687",),  # n = 2, position = around
}
FINAL = "detection.threshold_levels=[L1,L2]"
SOURCES = {
    "check": "P8_phase0_v3.txt §7 (overrides) and P8_phase1_submit.txt (2 jobs, detect after "
    "watermark)",
    "dev": "P8_phase0_v3.txt §7 (overrides), P8_phase2a_submit_A.txt and _B.txt (1 job per stage; "
    "calibrate after detect)",
    "clean": "P8_phase3_<m>.txt (1 job per stage and level group, 16 cells on L1+L2 and 8 on L3; "
    "L3 on ClassEval with the L3 image); overrides of the test split reconstructed as those of "
    "phase 0 with splits=[test]; execute on the marked code only (execution.sources, as the "
    "chains), since the logs count 16 cells and not the canonical and baseline ones",
    "attacks": "P8_phase4_<m>.txt (attack 1 job, execute 2, detect 1, metrics 1; 128 cells on "
    "L1+L2 and 24 on L3) and ADR-020 §8 (points); the hashes are those of bench.chains "
    "(POSTHOC_POINTS, P7A_REDUCED); execute on the attacked code only, as the chains",
}


def _hydra_list(items: Sequence[str], quote: bool = False) -> str:
    """Returns a Hydra list (``[a,b]``, or ``['a','b']`` with ``quote``).

    Args:
        items: Elements of the list.
        quote: Whether to quote every element.
    """
    return "[" + ",".join(repr(i) if quote else i for i in items) + "]"


def _base(method: str, split: str, levels: str, points: Sequence[str] = ()) -> tuple[str, ...]:
    """Returns the overrides shared by the steps of P8 (as in the dry runs of phase 0).

    Args:
        method: Method of P8.
        split: ``dev`` or ``test``.
        levels: Hydra list of the levels.
        points: ``hpo.points`` (``multimark_m24`` only).
    """
    chosen = (f"hpo.points={_hydra_list(points, quote=True)}",) if points else ()
    return ("languages=[python]", "hpo.use_selected=false", f"methods=[{method}]",
            f"levels={levels}", f"splits=[{split}]", f"hpo.grid={method}", *chosen)  # fmt: skip


def _l3(wmb: str) -> tuple[str, ...]:
    """Returns the overrides of L3: ClassEval only and the L3 sandbox image.

    Args:
        wmb: Data folder on the cluster (``$WMB``).
    """
    return ("posthoc_datasets=[classeval]", f"execution.image_sif={wmb}/containers/sandbox_l3.sif",
            f"execution.image_dir={wmb}/containers/sandbox_l3_dir")  # fmt: skip


def _attacks(points: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Returns the overrides of the attacked steps.

    Args:
        points: Chosen points of each attack.
    """
    hashes = [h for chosen in points.values() for h in chosen]
    return (f"attacks={_hydra_list(list(points))}",
            f"attack_points={_hydra_list(hashes, quote=True)}")  # fmt: skip


def p8_steps(method: str, wmb: str) -> list:
    """Returns the steps of a P8 method, as :class:`bench.chains.Step` objects.

    Args:
        method: Method of P8 (``multimark_m4`` … ``multimark_m24``).
        wmb: Data folder on the cluster (``$WMB``).

    Raises:
        ValueError: If ``method`` is not a method of P8.
    """
    from bench.chains import Step

    if method not in P8_METHODS:
        raise ValueError(f"{method} is not a method of P8: {P8_METHODS}")
    campaign = M24_CAMPAIGN if method == "multimark_m24" else ()
    steps: list = []

    def add(key: str, stage: str, overrides: tuple[str, ...], jobs: int, needs: Sequence[str]):
        steps.append(Step(f"{method}/{key}", "ivan", stage, overrides, jobs=jobs,
                          needs=tuple(f"{method}/{n}" for n in needs)))  # fmt: skip

    if method == "multimark_m24":
        check = (*_base(method, "test", "[L1]", M24_CHECK), "attacks=[]")
        add("check/watermark", "watermark", check, 2, ())
        add("check/detect", "detect", check, 2, ("check/watermark",))
    dev = (*_base(method, "dev", "[L1,L2]", campaign), "attacks=[]")
    add("dev/watermark", "watermark", dev, 1, ())
    add("dev/detect", "detect", dev, 1, ("dev/watermark",))
    add("dev/calibrate", "calibrate", dev, 1, ("dev/detect",))
    for group, levels, extra, points in (
        ("L12", "[L1,L2]", (), POINTS_L12),
        ("L3", "[L3]", _l3(wmb), POINTS_L3),
    ):
        clean = (*_base(method, "test", levels, campaign), "attacks=[]", *extra)
        add(f"{group}/watermark", "watermark", clean, 1, ("dev/calibrate",))
        add(f"{group}/execute", "execute", (*clean, "execution.sources=[llm_watermarked]"), 1,
            (f"{group}/watermark",))  # fmt: skip
        add(f"{group}/detect", "detect", clean, 1, (f"{group}/watermark",))
        add(f"{group}/metrics", "metrics", (*clean, FINAL), 1,
            (f"{group}/execute", f"{group}/detect"))  # fmt: skip
        attacked = (*_base(method, "test", levels, campaign), *_attacks(points), *extra)
        prefix = f"{group}/attacks"
        add(f"{prefix}/attack", "attack", attacked, 1, (f"{group}/metrics",))
        add(f"{prefix}/execute", "execute", (*attacked, "execution.sources=[attacked]"), 2,
            (f"{prefix}/attack",))  # fmt: skip
        add(f"{prefix}/detect", "detect", attacked, 1, (f"{prefix}/attack",))
        add(f"{prefix}/metrics", "metrics", (*attacked, FINAL), 1,
            (f"{prefix}/execute", f"{prefix}/detect"))  # fmt: skip
    return steps
