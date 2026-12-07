"""One-command, re-runnable setup for a Colab session. Every step is skipped if already done.

python setup.py                      # data + test sets (+ restore runs from Drive or an uploaded zip)
python setup.py --store /content/drive/MyDrive/aps360   # keep downloads and runs on Google Drive

Steps:
  1. DIV2K + Set5/Set14/B100 (cached in --store if given, so later sessions copy instead of download)
  2. DIV2K -> .npy for fast training
  3. fixed test sets (seeded; checks the sha256)
  4. restore runs/ from --store, or from /content/runs_backup.zip if you uploaded one
"""
import argparse
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--store', default=None, help='persistent folder, e.g. on Google Drive')
ap.add_argument('--runs', default='/content/runs')
ap.add_argument('--backup_zip', default='/content/runs_backup.zip')
args = ap.parse_args()

DATA = Path('data')
BENCH = DATA / 'benchmark'
EXPECTED_HASH_END = 'a0a003a'
DOWNLOADS = {
    'DIV2K_train_HR.zip': 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip',
    'DIV2K_valid_HR.zip': 'http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip',
    'Set5_HR.tar.gz': 'https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data/Set5_HR.tar.gz',
    'Set14_HR.tar.gz': 'https://huggingface.co/datasets/eugenesiow/Set14/resolve/main/data/Set14_HR.tar.gz',
    'BSD100_HR.tar.gz': 'https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz',
}
store = Path(args.store) if args.store else None
if store:
    (store / 'cache').mkdir(parents=True, exist_ok=True)


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def fetch(fname, dest_dir):
    """Get an archive into dest_dir: from the store cache if present, else download (and cache it)."""
    dest = Path(dest_dir) / fname
    if dest.exists():
        return dest
    cached = store / 'cache' / fname if store else None
    if cached and cached.exists():
        print(f'  copying {fname} from store')
        shutil.copy(cached, dest)
    else:
        print(f'  downloading {fname}')
        sh(f'wget -q -O "{dest}" "{DOWNLOADS[fname]}"')
        if cached:
            shutil.copy(dest, cached)
    return dest


t0 = time.time()
print('[1/4] data')
DATA.mkdir(exist_ok=True)
BENCH.mkdir(exist_ok=True)
for split in ('train', 'valid'):
    folder = DATA / f'DIV2K_{split}_HR'
    if not folder.is_dir() or len(list(folder.glob('*.png'))) < (800 if split == 'train' else 100):
        z = fetch(f'DIV2K_{split}_HR.zip', DATA)
        sh(f'unzip -qo "{z}" -d {DATA}')
        z.unlink()
    print(f'  DIV2K {split}: ok')
for short, arch, inner in (('Set5', 'Set5_HR.tar.gz', 'Set5_HR'), ('Set14', 'Set14_HR.tar.gz', 'Set14_HR'),
                           ('B100', 'BSD100_HR.tar.gz', 'BSD100_HR')):
    if not (BENCH / short).is_dir():
        a = fetch(arch, BENCH)
        sh(f'tar -xzf "{a}" -C {BENCH}')
        (BENCH / inner).rename(BENCH / short)
        a.unlink()
    print(f'  {short}: {len(list((BENCH / short).glob("*.png")))} images')

print('[2/4] .npy conversion')
for split, n in (('train', 800), ('valid', 100)):
    out = DATA / f'div2k_{split}_npy'
    if len(list(out.glob('*.npy'))) < n:
        sh(f'python prepare_data.py --src data/DIV2K_{split}_HR --dst {out}')
    print(f'  {split}: ok')

print('[3/4] fixed test sets')
if not Path('testsets/MANIFEST.txt').exists():
    sh('python make_testsets.py --bench_root data/benchmark --sets Set5 Set14 B100')
line = Path('testsets/MANIFEST.txt').read_text().strip().splitlines()[-1]
ok = line.endswith(EXPECTED_HASH_END)
print(f'  {line}  ->  {"OK" if ok else "MISMATCH: stop and check"}')
if not ok:
    raise SystemExit('Test-set hash does not match the one in the report.')

print('[4/4] restore runs')
runs = Path(args.runs)
runs.mkdir(parents=True, exist_ok=True)
if store and (store / 'runs').is_dir():
    shutil.copytree(store / 'runs', runs, dirs_exist_ok=True)
    print(f'  restored from {store / "runs"}')
elif Path(args.backup_zip).exists():
    with zipfile.ZipFile(args.backup_zip) as z:
        z.extractall(runs.parent)
    print(f'  restored from {args.backup_zip}')
else:
    print('  nothing to restore (upload runs_backup.zip to /content first if you have one)')
print('  runs present:', ', '.join(sorted(p.name for p in runs.iterdir() if p.is_dir())) or 'none')
print(f'setup done in {time.time() - t0:.0f}s')
