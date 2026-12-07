"""PSNR / SSIM on your own photos (new data): each photo is downscaled by 2 with the same
MATLAB-style bicubic resize, super-resolved, and compared with the original photo.

python phone_eval.py --phone_dir /content/data --methods bicubic /content/runs/srcnn/best.pt \
    /content/runs/edsr_mix_s1/best.pt /content/runs/degaware_mix_s1/best.pt
"""
import argparse
from pathlib import Path

import numpy as np

from evaluation import bicubic_fn, model_fn, write_csv
from imresize import imresize
from metrics import psnr_y, ssim_y
from utils import list_images, read_rgb

ap = argparse.ArgumentParser()
ap.add_argument('--phone_dir', default='/content/data')
ap.add_argument('--methods', nargs='+', required=True)
ap.add_argument('--exclude', nargs='*', default=['IMG_8017', 'IMG_9340'],
                help='photos left out (licence plates / a person)')
ap.add_argument('--max_side', type=int, default=1200)
ap.add_argument('--out', default='/content/runs/results/phone_eval.csv')
args = ap.parse_args()

fns = {}
for m in args.methods:
    if m == 'bicubic':
        fns['bicubic'] = bicubic_fn(2)
        continue
    import torch
    from models import build_model
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(m, map_location=dev, weights_only=False)
    model = build_model(ck['cfg']).to(dev).eval()
    model.load_state_dict(ck['model'])
    fns[Path(m).parent.name] = model_fn(model, dev)

rows = []
photos = [p for p in list_images(args.phone_dir) if p.stem not in args.exclude]
for p in photos:
    hr = read_rgb(p)
    s = min(1.0, args.max_side / max(hr.shape[:2]))
    if s < 1:
        hr = imresize(hr, s)
    hr = hr[:hr.shape[0] // 2 * 2, :hr.shape[1] // 2 * 2]
    lr = imresize(hr, 0.5)
    for name, fn in fns.items():
        sr = fn(lr)[0]
        rows.append(dict(photo=p.name, method=name, psnr=psnr_y(sr, hr, 2), ssim=ssim_y(sr, hr, 2)))

names = list(fns)
print(f'{len(photos)} photos: ' + ', '.join(p.name for p in photos))
print(f'\n{"photo":16s}' + ''.join(f'{n[:16]:>18s}' for n in names))
for p in photos:
    vals = [next(r for r in rows if r['photo'] == p.name and r['method'] == n)['psnr'] for n in names]
    print(f'{p.name:16s}' + ''.join(f'{v:18.2f}' for v in vals))
print(f'{"MEAN PSNR":16s}' + ''.join(f'{np.mean([r["psnr"] for r in rows if r["method"] == n]):18.2f}' for n in names))
print(f'{"MEAN SSIM":16s}' + ''.join(f'{np.mean([r["ssim"] for r in rows if r["method"] == n]):18.4f}' for n in names))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
write_csv(args.out, rows)
