# Phase II: QCBM validation and bounded reproduction

Read [REPORT.md](REPORT.md) for forensic findings, current results, manuscript corrections and limitations. The [approved strict-county reference](../approved/README.md) is unchanged from Phase I. Original source files and historical results are preserved. No QAE implementation or external Risk-QAE package is included.

Use a **full, non-shallow** clone on `validation/classical-mc` (historical Git object required), Python 3.12.16 and the pinned five core SDK/scientific packages plus Matplotlib. Run from the repository root in a separate environment; use new output directories so no prior evidence is overwritten.

```sh
python -m venv .venv-qcbm
source .venv-qcbm/bin/activate
pip install -r validation/qcbm/requirements_qcbm.txt
python validation/qcbm/qcbm_validate.py --repo . --out work/preflight --tests-only
python validation/qcbm/qcbm_validate.py --repo . --out work/primary
python validation/qcbm/qcbm_analysis.py --repo . --out work/primary --archive validation/qcbm/historical_archive
python validation/qcbm/independent_check.py --out work/primary --approved validation/approved/size_pmf.csv
python validation/qcbm/qcbm_replay.py --repo . --out work/primary
python validation/qcbm/qcbm_figure7.py --repo . --primary work/primary --out work/figure7
python validation/qcbm/independent_check.py --out work/figure7 --approved validation/approved/size_pmf.csv --figure7
```

The primary design is 3 scenarios × 5 objectives × 5 paired seed blocks (75 pipelines). The separate Figure7 design uses JS, original figure seed labels 20–23, and 2 strict-county scenarios with the manuscript's 1000-evaluation cap (8 pipelines); these are new seeded repetitions, not numerically identical historical reruns. Before full execution, use `--pilot` with a separate path and check runtime/resources. All per-call ledgers have explicit requested/returned shots, counts, seeds, phases, and wall times; completed paths can be re-read without re-execution. An incomplete ledger is intentionally rejected rather than overwritten. No expensive or hardware experiment needed.

Run `python validation/approved_reference.py --out work/approved` for the approved counts/PMF and selected classical reference manifest. Add `--arrays outputs` to verify previously generated million-year strict-county arrays. The full per-attempt evidence archive (including stopped software-version pilot, deterministic replay, figure audit, PNG/PDF figures and ledgers) is retained separately in the review bundle. Repository includes compact numerical outputs and vector figures. Never infer simulator training or physical acceptance from archived conditional metrics alone.

The integrated test runner was separately executed again after relocating the audit scripts to this directory and verifying the historical source SHA256. Eleven deterministic QCBM check groups (4,096 extra repeatability-test shots) and 11 original classical unit tests passed. Independent checker uses its own metric formulas and the approved county counts, not the archived objective functions.
