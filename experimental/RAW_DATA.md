# Original public experimental inputs

See `raw_inputs.json` for URLs, exact local names and SHA-256 values. The raw files are external dependencies rather than redistributed software assets. Existing derived observations, plots, certificates and replay arrays are bundled in the two experimental subdirectories and in graphics inputs.

1. Download `Stress relaxation.zip` from the Roels Zenodo record (10.5281/zenodo.14983287).
2. Download only the specimen `009_T02_R02.7z` and matching three CSVs from the NIST record (10.18434/mds2-3795). The locally supplied `New folder (2).zip` contains the 36 DIC export CSV files and section-coordinate data from the specimen. If starting from the upstream 7z, extract the corresponding exported field CSV files and section data, then pack the same files into a ZIP with the expected local name. No nominal export times should be substituted for the physical trigger timestamps.
3. Name the load-frame CSV and mapping CSV exactly as in `raw_inputs.json` (the `(1)` suffixes are local filenames, not the upstream names). `select_frames.csv` retains its original name.
4. Run `python tools/stage_raw_inputs.py PATH_TO_LOCAL_DOWNLOADS` from the repository root. A mismatched hash is reported; only use a repacked DIC ZIP if its contents are verified. A fresh download should be independently checked if other hashes differ.
5. Follow the archived replay instructions. The earlier elastomer replay README describes the NIST synchronization limitation at that historical stage; `nist_replay_final/README.md` is the later synchronized reconstruction and takes precedence.
