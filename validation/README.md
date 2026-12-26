# Classical validity audit
Review branch `validation/classical-mc`, from `main` at aa709c419cfa8274a701471ff35c9d5918f7ea76. Original scripts and data are not modified. This directory is a separate classical-only reproducibility audit. Full history required for historical replay.

With Python 3.12.16 and pinned requirements below:
```sh
python -m venv .venv-audit
source .venv-audit/bin/activate
pip install -r validation/requirements.txt
(cd validation && python -m unittest -v test_reproduce.py)
python validation/reproduce.py --out outputs
python validation/sensitivity.py --out outputs
python validation/lookup_exact.py > outputs/lookup_exact.json
python validation/verify.py --out outputs
python validation/figures.py --src outputs --dest outputs/figures
```

The unmodified historical revision is replayed in memory with explicit seeds and toggles (not exact unrecovered original random draws), then corrected one-million-year paths are regenerated. No quantum imports/experiments. Output arrays, diagnostics, plots, raw-count PMFs and manifests regenerate locally; only compact outputs are tracked. See REPORT.md for root causes, candidate remedies, and required review decisions. No manuscript edits or merging authorized.
