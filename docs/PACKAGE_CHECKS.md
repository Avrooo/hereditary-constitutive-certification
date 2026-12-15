# v2.0.0 packaging checks

- Verified 648 inherited SHA-256 entries.
- Final PDF preserved byte-for-byte; 43 pages, 17 figure captions, 63 bibliography labels verified.
- 187 Python scripts parsed successfully.
- External raw-input checksum matches: 5/5; see raw_input_check.json. Raw data excluded from the public package.
- CM07-A/B/CDE full research modules, dependencies and stored audit files included.
- Exact final layout source is not supplied; preceding CM10 source and final overview page extract included.
- Packaging does not constitute a full independent rerun of the finite element or optimization studies.

## Fresh saved-data replays on disposable copies

`cm07_cde/convergence_audit.py` and `cm07_cde/audit.py` passed:

```text
{'threshold_tests': 72, 'threshold_decisive': 7, 'threshold_unresolved': 65, 'wrong_decisions': 0, 'equality_tests': 8, 'goal_lag_checks': 16, 'max_goal_over_exact': 1.0299962170720787}
replayed 12 certificates; 18 spatial objectives; max stationarity 6.353424730765056e-15 max equilibrium 2.0816681711721685e-16
```
