"""Split of the C++ repositories of The Stack between the uses, and attack pools (M10).

Usage (with bench-core, login node, after the ``attack_pools`` stage):
    python scripts/thestack_partition_report.py [--artifacts DIR]

From the manifest of ``data/attack_pools/cpp.json`` it prints, for each bucket of the fixed
partition by repository (``negatives.thestack_partition``, cluster_info §8.5): fraction,
repositories, files and extracted functions, with the need of each use. Then, for the four
languages, the entries left after each filter of the pools of comments and names (ADR-012), so
that they can be compared.

Attributes:
    DEFAULT_ARTIFACTS: Root of the artifacts on the cluster.
    LANGUAGES: Languages of the attack pools.
    NEEDS: Use and need in functions of each bucket (SPEC §10.2, §10.4;
        configs/negatives/default.yaml).
    MIN_POOL: Minimum entries per list for the C++ pool to be comparable with the others (order
        of 10^4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_ARTIFACTS = "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/artifacts"
LANGUAGES = ("python", "java", "cpp", "javascript")
NEEDS = {
    "l3_test": ("prompt e negativi del Livello 3", 500 + 10_000),
    "l1_test": ("integrazione dei negativi di test L1", 928 - 140),
    "dev": ("integrazione dei negativi di sviluppo L1 e L1+L2", 2000 - 24),
    "attack_pools": ("raccolte di commenti e nomi degli attacchi", None),
}
MIN_POOL = 5_000


def _manifest(root: Path, language: str) -> dict:  # type: ignore[type-arg]
    """Reads the manifest of the attack pools of a language.

    Args:
        root: Root of the artifacts.
        language: Language.

    Returns:
        The manifest; empty (after printing a message) if it is missing.
    """
    path = root / "data" / "attack_pools" / f"{language}.json.manifest.json"
    if not path.is_file():
        sys.stdout.write(f"missing {path}: run stage attack_pools first\n")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    """Prints the partition and the pools.

    Returns:
        0 if every need is met, 1 if a bucket or the C++ pool is insufficient.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    root = Path(parser.parse_args().artifacts)
    status = 0
    cpp = _manifest(root, "cpp").get("extra", {})
    partition = cpp.get("thestack_partition", {})
    fractions = cpp.get("partition_fractions", {})
    sys.stdout.write("##### The Stack C++: ripartizione per repository (disgiunta fra usi)\n")
    sys.stdout.write(
        f"{'bucket':<14}{'quota':>7}{'repo':>9}{'file':>9}{'funzioni':>11}  uso (fabbisogno)\n"
    )
    for bucket, info in partition.items():
        use, need = NEEDS.get(bucket, ("?", None))
        flag = ""
        if need is not None:
            flag = "OK" if info["functions"] >= need else "INSUFFICIENTE"
            if flag != "OK":
                status = 1
        sys.stdout.write(
            f"{bucket:<14}{fractions.get(bucket, 0):>7.2f}{info['repos']:>9}{info['files']:>9}"
            f"{info['functions']:>11}  {use} ({need if need is not None else '-'}) {flag}\n"
        )
    sys.stdout.write("\n##### raccolte degli attacchi: voci rimaste dopo ogni filtro\n")
    for language in LANGUAGES:
        extra = _manifest(root, language).get("extra", {})
        stats = extra.get("stats")
        if not stats:
            continue
        sys.stdout.write(f"\n--- {language}: {json.dumps(stats['functions'])}\n")
        for kind in ("comments", "names"):
            table = stats[kind]
            steps = " -> ".join(f"{k} {v}" for k, v in table["left_after"].items())
            sys.stdout.write(
                f"{kind:<9} raw {table['raw']} -> {steps}; disponibili {table['available']}, "
                f"tenuti {table['kept']}\n"
            )
            if language == "cpp" and table["available"] < MIN_POOL:
                sys.stdout.write(f"  C++ {kind}: meno di {MIN_POOL} voci, raccolta insufficiente\n")
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
