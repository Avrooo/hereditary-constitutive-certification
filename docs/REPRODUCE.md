# Reproduction guide

Work on a copy. The SHA-256 manifest describes archived bytes, not regenerated files. Some full numerical replays may be expensive. See the README in each original module in `research/legacy/` and `research/v3_stage*` for the original entry points and limitations.

## Continuum studies

```bash
cd research/cm07_a
python run.py
python audit.py
python plot.py
cd ../cm07_b
python run.py
python matched_spectral.py
python residual_linear.py
python audit.py
python plot.py
cd ../cm07_cde
python goal.py
python mecr.py
python mecr_spatial.py
python audit.py
python convergence_audit.py
python plot.py
```

CM07-CDE uses the CM07-A/B sibling directories. These studies use manufactured examples or known linear generating laws. The audit scripts can replay stored data without rerunning every optimization.

## Experiments

Follow `experimental/RAW_DATA.md` and the READMEs in `experimental/experimental_replay/` and `experimental/nist_replay_final/`. `python experimental/nist_replay_final/verify_interior.py` checks the stored rational membrane certificate without raw measurements.

## Graphics and manuscript

`manuscript/CMAME_Final_Manuscript.pdf` is the exact final PDF. `python tools/build_paper.py` compiles the preceding CM10 editable source, not the final redesigned PDF. `python tools/build_historical_paper.py` preserves the earlier graphics-era helper. See `graphics/README.md`, `submission/audit/` and CM07-B/CDE plotting scripts for scientific graphics. The exact final overview drawing source is not available; its page extract is supplied in `manuscript/`.
