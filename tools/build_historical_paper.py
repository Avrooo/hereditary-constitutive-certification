"""Synchronize final figure PDFs and compile the current LaTeX source."""
from pathlib import Path
import csv, shutil, subprocess
P=Path(__file__).resolve().parents[1]; G=P/'graphics'; M=G/'manuscript'; (M/'figures').mkdir(exist_ok=True)
for r in csv.DictReader((G/'FIGURE_PROVENANCE.csv').open()):
    if not r['Final figure'].isdigit(): continue
    f=G/'figures'/(r['File stem']+'.pdf'); shutil.copy2(f,M/'figures'/f.name)
subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','CMAME_Graphics_Final.tex'],cwd=M,check=True)
