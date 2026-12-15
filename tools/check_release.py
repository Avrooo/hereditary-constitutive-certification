"""Verify immutable release bytes and key input files."""
from pathlib import Path
import hashlib,json
import fitz
P=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
errors=[]; count=0
for line in (P/"SHA256SUMS.txt").read_text().splitlines():
    h,n=line.split("  ",1);p=P/n;count+=1
    if not p.is_file() or sha(p)!=h:errors.append(n)
if errors:raise SystemExit("Checksum mismatch: "+str(errors))
m=json.loads((P/"docs/final_manuscript_metadata.json").read_text())
with fitz.open(P/"manuscript/CMAME_Final_Manuscript.pdf") as d: assert len(d)==43
assert sha(P/"manuscript/CMAME_Final_Manuscript.pdf")==m["sha256"]
for f in ["research/cm07_a/verification.json","research/cm07_b/audit_summary.json","research/cm07_cde/audit.py","research/cm07_cde/spatial_mecr_audit.csv","research/cm07_cde/near_threshold.csv","research/v3_stage3/solver_progress.py","research/v3_stage4/hex_8_0_1200.npz","experimental/nist_replay_final/interior_arrays.npz","experimental/experimental_replay/elastomer_certificates.json","manuscript/cm10_source_snapshot/CM08.tex"]:assert (P/f).is_file(),f
assert len(list((P/"manuscript/cm10_source_snapshot/figures").glob("*.pdf")))==17
print(f"PASS: {count} checksums; exact final PDF; key research inputs present.")
