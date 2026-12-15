"""Compile the preceding CM10 editable source, not the final supplied PDF."""
from pathlib import Path
import subprocess
P=Path(__file__).resolve().parents[1]/"manuscript/cm10_source_snapshot"
subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","CM08.tex"],cwd=P,check=True)
