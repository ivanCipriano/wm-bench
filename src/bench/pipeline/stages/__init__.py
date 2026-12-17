"""Concrete stages; importing this package fills ``bench.registry.STAGES``.

The imports are explicit (no discovery from the file system, SPEC §7.1).
"""

from bench.pipeline.stages import (
    acw_format,
    attack,
    attack_control,
    attack_pools,
    calibrate,
    detect,
    evalplus_groundtruth,
    execute,
    freeze,
    function_pools,
    generate_baseline,
    imperceptibility,
    metrics,
    prepare_data,
    promptmark_freq,
    remark,
    selftest,
    tune,
    watermark,
)

__all__ = [
    "acw_format",
    "attack",
    "attack_control",
    "attack_pools",
    "calibrate",
    "detect",
    "evalplus_groundtruth",
    "execute",
    "freeze",
    "function_pools",
    "generate_baseline",
    "imperceptibility",
    "metrics",
    "prepare_data",
    "promptmark_freq",
    "remark",
    "selftest",
    "tune",
    "watermark",
]
