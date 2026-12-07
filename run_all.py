"""Run every pending experiment in priority order. Finished runs are skipped, unfinished runs resume,
and runs/ is backed up after each one. Re-run the same command after any disconnect.

python run_all.py --status                 # what is done / partial / pending
python run_all.py                          # run all pending experiments (stages A..D)
python run_all.py --stages A B             # only some stages
python run_all.py --minutes 90             # don't start a run that wouldn't finish in 90 min
python run_all.py --report                 # evaluate new models + heatmap + curves + figures
python run_all.py --store /content/drive/MyDrive/aps360   # back up to Drive instead of a zip
"""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# name, stage, train.py arguments, iterations, estimated minutes on a Colab T4
EXPERIMENTS = [
    ('clean',            '0', '--model edsr', 30000, 15),
    ('degraded',         '0', '--model edsr --degraded', 30000, 15),
    ('degaware',         '0', '--model degaware --degraded', 30000, 28),
    ('degaware_mix',     'A', '--model degaware --degraded --clean_frac 0.33', 30000, 28),
    ('edsr_mix',         'A', '--model edsr --degraded --clean_frac 0.33', 30000, 17),
    ('edsr9_mix',        'B', '--model edsr --blocks 9 --degraded --clean_frac 0.33', 30000, 18),
    ('oracle_mix',       'B', '--model oracle --degraded --clean_frac 0.33', 30000, 28),
    ('srcnn',            'B', '--model srcnn', 30000, 10),
    ('abl_base',         'C', '--model edsr', 10000, 5),
    ('abl_plain',        'C', '--model plain', 10000, 5),
    ('abl_b4',           'C', '--model edsr --blocks 4', 10000, 4),
    ('abl_b16',          'C', '--model edsr --blocks 16', 10000, 9),
    ('abl_l2',           'C', '--model edsr --loss l2', 10000, 5),
    ('degaware_mix_s1',  'D', '--model degaware --degraded --clean_frac 0.33 --seed 1', 30000, 28),
    ('edsr_mix_s1',      'D', '--model edsr --degraded --clean_frac 0.33 --seed 1', 30000, 17),
]
# models shown in the heatmap / curves / comparison figures (whichever exist, in this order)
MAIN = ['srcnn', 'edsr_mix_s1', 'edsr9_mix', 'degaware_mix_s1', 'oracle_mix', 'edsr_mix', 'degaware_mix']
FIG_MODELS = ['srcnn', 'edsr_mix_s1', 'degaware_mix_s1']

ap = argparse.ArgumentParser()
ap.add_argument('--runs', default='/content/runs')
ap.add_argument('--store', default=None, help='persistent folder (e.g. Google Drive) to back up runs/ to')
ap.add_argument('--backup_zip', default='/content/runs_backup.zip')
ap.add_argument('--stages', nargs='*', default=['0', 'A', 'B', 'C', 'D'])
ap.add_argument('--only', nargs='*', help='run only these experiment names')
ap.add_argument('--minutes', type=float, default=None, help='time budget for this session')
ap.add_argument('--status', action='store_true')
ap.add_argument('--report', action='store_true')
ap.add_argument('--phone_dir', default='/content/data')
ap.add_argument('--dry_run', action='store_true')
args = ap.parse_args()
RUNS = Path(args.runs)


def progress(name):
    """Last logged iteration (0 if never started)."""
    log = RUNS / name / 'log.csv'
    if not log.exists():
        return 0
    rows = list(csv.DictReader(open(log)))
    return int(rows[-1]['iter']) if rows else 0


def state(name, iters):
    it = progress(name)
    if it >= iters and (RUNS / name / 'best.pt').exists():
        return 'done', it
    if it > 0 and (RUNS / name / 'last.pt').exists():
        return 'partial', it
    return 'pending', it


def print_status():
    print(f'{"experiment":18s} {"stage":5s} {"state":8s} progress')
    for name, stage, _, iters, mins in EXPERIMENTS:
        st, it = state(name, iters)
        print(f'{name:18s} {stage:5s} {st:8s} {it:>6}/{iters}  (~{mins} min)')


def backup():
    """Copy runs/ to the store, or zip it (last.pt kept only for unfinished runs, to stay small)."""
    if args.dry_run:
        return
    if args.store:
        dst = Path(args.store) / 'runs'
        shutil.copytree(RUNS, dst, dirs_exist_ok=True)
        print(f'  backed up to {dst}')
        return
    finished = {n for n, _, _, iters, _ in EXPERIMENTS if state(n, iters)[0] == 'done'}
    with zipfile.ZipFile(args.backup_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in RUNS.rglob('*'):
            if p.is_file() and not (p.name == 'last.pt' and p.parent.name in finished):
                z.write(p, p.relative_to(RUNS.parent))
    print(f'  backed up to {args.backup_zip} ({os.path.getsize(args.backup_zip) / 1e6:.0f} MB) '
          f'-- download it if this session might end')


def run(cmd):
    print('$', cmd, flush=True)
    if args.dry_run:
        return
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:                      # stream so Colab shows progress live
        if 'FutureWarning' in line or 'GradScaler' in line:
            continue
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise SystemExit(f'command failed: {cmd}')


def train_pending():
    t0 = time.time()
    todo = [e for e in EXPERIMENTS if e[1] in args.stages and (not args.only or e[0] in args.only)]
    for name, stage, extra, iters, mins in todo:
        st, it = state(name, iters)
        if st == 'done':
            print(f'[skip] {name}: done')
            continue
        left = mins * (1 - it / iters)
        if args.minutes is not None and (time.time() - t0) / 60 + left > args.minutes:
            print(f'[stop] {name} needs ~{left:.0f} min, more than the time left in this session')
            break
        print(f'\n=== {name} ({st}, ~{left:.0f} min) ===')
        run(f'{sys.executable} train.py --name {name} {extra} --iters {iters} --runs {RUNS} --resume')
        backup()
    print()
    print_status()


def report():
    out = RUNS / 'results'
    figs = out / 'figures'
    figs.mkdir(parents=True, exist_ok=True)
    ckpts = sorted(glob.glob(f'{RUNS}/*/best.pt'))
    names = [Path(c).parent.name for c in ckpts]
    run(f'{sys.executable} evaluate.py --skip_existing --methods bicubic {" ".join(ckpts)} --out {out}')
    main = [n for n in MAIN if n in names]
    if main:
        run(f'{sys.executable} make_heatmap.py --results {out} --methods {" ".join(main)} --out {figs}/heatmap_gain.png')
        run(f'{sys.executable} plot_curves.py {" ".join(str(RUNS / n) for n in main)}')
        if not args.dry_run:
            shutil.copy('results/figures/training_curves.png', figs)
    pick = ' '.join(str(RUNS / n / 'best.pt') for n in FIG_MODELS if n in names)
    if pick:
        for s, img, cond in (('Set14', 'comic.png', 'clean'), ('B100', '253027.png', 'b1.0_n5_q75'),
                             ('Set5', 'butterfly.png', 'b2.0_n10_q75')):
            run(f'{sys.executable} visualize.py --set {s} --image {img} --condition {cond} '
                f'--methods bicubic {pick} --out {figs}')
        if Path(args.phone_dir).is_dir() and any(Path(args.phone_dir).iterdir()):
            run(f'{sys.executable} visualize.py --phone_dir {args.phone_dir} --methods bicubic {pick} --out {figs}')
    backup()
    print(f'\nResults in {out}: table.md, summary.csv, figures/')


if args.status:
    print_status()
elif args.report:
    report()
else:
    train_pending()
