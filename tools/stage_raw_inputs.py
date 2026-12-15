"""Stage existing local raw files; no network downloads or licensing changes."""
from pathlib import Path
import argparse, hashlib, json, shutil
P = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('--allow-repacked-dic', action='store_true', help='Use only after verifying the extracted DIC files against the source record.')
a = parser.parse_args()
for entry in json.loads((P/'experimental/raw_inputs.json').read_text()):
    name=entry['filename']; src=a.source/name
    if not src.is_file(): raise SystemExit(f'Missing: {src}')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != entry['sha256']:
        if name=='New folder (2).zip' and a.allow_repacked_dic:
            print('WARNING: DIC ZIP checksum differs; proceeding under user-confirmed content equivalence.')
        else: raise SystemExit(f'Checksum mismatch: {name}. Inspect against original data before proceeding.')
    dst=P/'experimental'/name
    if src.resolve()!=dst.resolve(): shutil.copy2(src,dst)
    if name=='New folder (2).zip': shutil.copy2(src,P/'graphics/inputs/DIC_raw.zip')
    print('Staged:',name)
