"""Freezes the final configuration of a method (milestone M10, ADR-013).

Usage (with bench-core, login node, no job; a few seconds):
    python scripts/freeze_method.py METHOD | tee docs/milestone_logs/M10_freeze_METHOD.txt (a new
    file: do not overwrite a log already committed; if it exists, use another name)

It checks that the selection and the thresholds of the method are the final ones on L1+L2 and that
the grid has not changed; then it writes ``freeze/<method>.json`` and prints the record (date,
commit, configuration and sha256 of selection and threshold per cell). If the freeze is not possible
it exits with code 1 and lists what is missing. Run again on a method already frozen it only prints
the existing record: a new freeze would be a deviation (ADR-013).

``mcss`` and ``multimark`` (phase P6 of ``PIPELINE_metodo.md``, the specification of the MultiMark
library; ADR-019) are frozen from the registry ``configs/freeze/posthoc.yaml``, Python only: one
cell with a label per configuration, plus commit and patches of the library and the sha256 of the
configuration files and of the thresholds of the aggregated detection. For these methods the script
stops early if the repository has uncommitted changes (the tag ``p6-freeze`` goes on the commit of
the freeze): the log must therefore be written outside the repository and copied afterwards.

Attributes:
    METHODS: Methods that can be frozen.
    POSTHOC: Post-hoc methods, frozen from the registry on Python only.
    LANGUAGES: Languages of the freeze of the other methods; the unsupported ones are
        ``NOT_APPLICABLE``.
"""

from __future__ import annotations

import argparse
import sys

from bench.config.builder import load_experiment
from bench.domain.errors import BenchError
from bench.hpo.freeze import freeze_ref, load_freeze
from bench.pipeline.facade import BenchmarkFacade

METHODS = ("sweet", "acw", "stone", "promptmark", "mcgmark", "mcss", "multimark")
POSTHOC = ("mcss", "multimark")
LANGUAGES = "[python,java,cpp,javascript]"


def main() -> int:
    """Freezes the method (or reads its record) and prints the record.

    Returns:
        0, or 1 if the method is not frozen.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    method = args.method
    languages = "[python]" if method in POSTHOC else LANGUAGES
    cfg = load_experiment(
        ["paths=cluster", "stage=freeze", f"methods=[{method}]", f"languages={languages}"]
    )
    facade = BenchmarkFacade(cfg)
    prov = facade.provenance.provenance
    if method in POSTHOC and load_freeze(facade.store, method) is None and prov.repo_dirty:
        sys.stdout.write(f"##### {method}: NOT FROZEN\nthe repository has uncommitted changes "
                         f"{prov.repo_dirty_paths}: commit first (tag p6-freeze)\n")  # fmt: skip
        return 1
    try:
        report = facade.run_stage("freeze")
    except BenchError as exc:
        sys.stdout.write(f"##### {method}: NOT FROZEN\n{exc}\n")
        return 1
    record = load_freeze(facade.store, method)
    manifest = facade.store.read_manifest(freeze_ref(method))
    if record is None or manifest is None:
        sys.stdout.write(f"##### {method}: no freeze record after the stage\n")
        return 1
    state = "frozen now" if report.ran else "already frozen (record unchanged)"
    prov = manifest.provenance
    sys.stdout.write(
        f"##### {method}: {state}\n"
        f"frozen_at   {record.frozen_at.isoformat()}\n"
        f"commit      {prov.repo_commit} (dirty: {prov.repo_dirty})\n"
        f"levels      {record.levels}\n"
        f"grid_sha256 {record.grid_sha256} ({len(record.candidate_hashes)} candidates)\n"
        f"record      {freeze_ref(method).path} (sha256 {manifest.data_sha256})\n"
    )
    if record.library_commit is not None:
        sys.stdout.write(f"library     {record.library_commit} "
                         f"(patches sha256 {record.library_patches_sha256})\n")  # fmt: skip
        for name, sha in record.files_sha256.items():
            sys.stdout.write(f"  configs/{name:<40} {sha}\n")
        for path, sha in record.aggregated_sha256.items():
            sys.stdout.write(f"  {path:<48} {sha}\n")
    for cell in record.cells:
        if cell.not_applicable:
            sys.stdout.write(f"  {cell.model_id:<20} {cell.language:<11} NOT_APPLICABLE\n")
            continue
        sys.stdout.write(
            f"  {cell.model_id:<20} {cell.language:<11} {cell.label or '':<14}{cell.config_hash} "
            f"{cell.hparams}  τ {cell.threshold}  constraint {cell.constraint_satisfied}\n"
            f"      selection sha256 {cell.selected_sha256}\n"
            f"      threshold sha256 {cell.threshold_sha256}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
