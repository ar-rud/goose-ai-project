import argparse
import json
import os
import re
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)

IGNORE = 255

_VEG = ['bush', 'crops', 'forest', 'hedge', 'high_grass', 'leaves', 'low_grass', 'moss',
        'scenery_vegetation', 'tree_crown', 'tree_root', 'tree_trunk']
_CONSTR = ['bridge', 'building', 'container', 'debris', 'fence', 'guard_rail', 'tunnel', 'wall', 'wire']
_VEH = ['bicycle', 'bus', 'car', 'caravan', 'heavy_machinery', 'kick_scooter', 'motorcycle',
        'on_rails', 'trailer', 'truck', 'military_vehicle']
_ROAD_PARTS = ['bikeway', 'curb', 'pedestrian_crossing', 'rail_track', 'road_marking', 'sidewalk']
_OBJ = ['barrel', 'obstacle', 'pipe', 'pole', 'rock', 'street_light']
_SIGN = ['barrier_tape', 'boom_barrier', 'misc_sign', 'road_block', 'traffic_cone', 'traffic_light', 'traffic_sign']
_COMMON = {**dict.fromkeys(_VEG, 'vegetation'), 'sky': 'sky', **dict.fromkeys(_CONSTR, 'construction'),
           **dict.fromkeys(_VEH, 'vehicle'), **dict.fromkeys(['ego_vehicle', 'outlier', 'undefined'], 'void'),
           **dict.fromkeys(['person', 'rider'], 'human'), 'water': 'water', 'animal': 'animal'}

SCHEMES = {
    'v1': dict(
        classes=['vegetation', 'terrain', 'sky', 'construction', 'vehicle', 'road',
                 'object', 'void', 'sign', 'human', 'water', 'animal'],
        mapping={**_COMMON, **dict.fromkeys(['asphalt', 'cobble', 'gravel', 'snow', 'soil'], 'terrain'),
                 **dict.fromkeys(_ROAD_PARTS, 'road'), **dict.fromkeys(_OBJ, 'object'),
                 **dict.fromkeys(_SIGN, 'sign')},
        rare=['vehicle', 'sign', 'human', 'water', 'animal']),
    'v2': dict(
        classes=['vegetation', 'terrain', 'sky', 'construction', 'vehicle', 'road',
                 'object', 'void', 'sign', 'human', 'water', 'animal'],
        mapping={**_COMMON, **dict.fromkeys(['gravel', 'snow', 'soil'], 'terrain'),
                 **dict.fromkeys(['asphalt', 'cobble'] + _ROAD_PARTS, 'road'),
                 **dict.fromkeys(_OBJ, 'object'), **dict.fromkeys(_SIGN, 'sign')},
        rare=['vehicle', 'sign', 'human', 'water', 'animal']),
}

IMG_EXT = ('.png', '.jpg', '.jpeg')
LABEL_SUFFIX = '_labelids.png'
SKIP_IMG = ('_labelids', '_color', '_instanceids')
NON_RGB = re.compile(r'nir|depth|thermal|(^|_)ir($|_)')
THUMB = (64, 32)
NEW_RARE_MIN_PX = 200


def build_lut(mapping_csv, void_ignore, scheme):
    classes, mapping = scheme['classes'], scheme['mapping']
    void_id = classes.index('void')
    df = pd.read_csv(mapping_csv)
    missing = set(df['class_name']) - set(mapping)
    if missing:
        raise SystemExit(f'No super-category for classes: {sorted(missing)}')
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for name, key in zip(df['class_name'], df['label_key']):
        cid = classes.index(mapping[name])
        lut[int(key)] = IGNORE if (void_ignore and cid == void_id) else cid
    return lut


def timestamp_of(base):
    nums = re.findall(r'\d{6,}', base)
    return int(nums[-1]) if nums else 0


def find_pairs(src, img_suffix=None):
    src = Path(src)
    pairs, unmatched = [], 0
    for lbl in sorted((src / 'labels').rglob('*' + LABEL_SUFFIX)):
        rel = lbl.parent.relative_to(src / 'labels')
        base = lbl.name[:-len(LABEL_SUFFIX)]
        img_dir = src / 'images' / rel
        cands = [p for p in img_dir.glob(base + '*')
                 if p.suffix.lower() in IMG_EXT and not any(s in p.stem for s in SKIP_IMG)]
        if img_suffix:
            cands = [p for p in cands if any(p.stem.endswith(sfx) for sfx in img_suffix)]
        if not cands:
            unmatched += 1
            continue
        cands.sort(key=lambda p: (NON_RGB.search(p.stem[len(base):].lower()) is not None, len(p.name), p.name))
        parts = rel.parts
        scenario = '/'.join(parts[1:]) or 'root'
        pairs.append(dict(split=parts[0], scenario=scenario, platform=scenario.split('_')[0], base=base,
                          img_suffix=cands[0].stem[len(base):], n_cands=len(cands),
                          src_img=str(cands[0]), src_mask=str(lbl), ts=timestamp_of(base)))
    return pairs, unmatched


def process_one(args):
    item, dst, long_side, lut, jpeg_q, num_classes = args
    img = cv2.imread(item['src_img'], cv2.IMREAD_COLOR)
    m = cv2.imread(item['src_mask'], cv2.IMREAD_UNCHANGED)
    if img is None or m is None:
        return None
    if m.ndim == 3:
        m = m[..., 0]
    if img.shape[:2] != m.shape[:2]:
        return dict(err=f"size mismatch {img.shape[:2]} vs {m.shape[:2]}: {item['src_img']}")
    raw_max = int(m.max())
    m = lut[m]

    h, w = m.shape
    s = min(1.0, long_side / max(h, w))
    nw, nh = int(round(w * s)), int(round(h * s))
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    m_r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)

    rel = Path(item['split']) / item['scenario'] / item['base']
    out_img = Path(dst) / 'img' / rel.with_suffix('.jpg')
    out_mask = Path(dst) / 'mask' / rel.with_suffix('.png')
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_mask.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_img), img_r, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q]) or not cv2.imwrite(str(out_mask), m_r):
        raise OSError(f"Failed to write {out_img} or {out_mask}")

    hist = np.bincount(m_r[m_r != IGNORE].ravel(), minlength=num_classes)[:num_classes]
    thumb = cv2.resize(cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY), THUMB, interpolation=cv2.INTER_AREA)
    thumb = thumb.astype(np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return dict(img=out_img.relative_to(dst).as_posix(), mask=out_mask.relative_to(dst).as_posix(),
                orig_w=w, orig_h=h, w=nw, h=nh, raw_max=raw_max, hist=hist, thumb=thumb)


def frame_distance(a, b):
    d_img = np.abs(a['thumb'] - b['thumb']).mean() / 2.0
    pa = a['hist'] / max(a['hist'].sum(), 1)
    pb = b['hist'] / max(b['hist'].sum(), 1)
    d_cls = np.abs(pa - pb).sum() / 2.0
    return d_img + d_cls


def select(df, thumbs, hists, tau, rare_factor, rare_min_frac, rare_ids):
    keep = np.zeros(len(df), dtype=bool)
    for _, g in df.groupby(['split', 'scenario'], sort=False):
        last = None
        for i in g.sort_values('ts').index:
            cur = dict(thumb=thumbs[i], hist=hists[i])
            tot = max(hists[i].sum(), 1)
            is_rare = hists[i][rare_ids].sum() / tot >= rare_min_frac
            thr = tau * (rare_factor if is_rare else 1.0)
            new_rare = last is not None and np.any((cur['hist'][rare_ids] >= NEW_RARE_MIN_PX) & (last['hist'][rare_ids] == 0))
            if last is None or new_rare or frame_distance(cur, last) >= thr:
                keep[i] = True
                last = cur
    return keep


def tune_tau(df, thumbs, hists, target, rare_factor, rare_min_frac, rare_ids):
    lo, hi = 0.0, 2.0
    best = (float("inf"), 0.0)
    for _ in range(25):
        mid = (lo + hi) / 2
        frac = select(df, thumbs, hists, mid, rare_factor, rare_min_frac, rare_ids).mean()
        best = min(best, (abs(frac - target), mid))
        if frac > target:
            lo = mid
        else:
            hi = mid
    return best[1]


def sync_folders(dst, df):
    dropped = dst.parent / (dst.name + '_dropped')
    moved = 0
    for _, r in df.iterrows():
        for col in ('img', 'mask'):
            here, there = dst / r[col], dropped / r[col]
            src, tgt = (there, here) if r['keep'] else (here, there)
            if src.exists() and not tgt.exists():
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(tgt))
                moved += 1
    n_main = sum(1 for _ in (dst / 'img').rglob('*.jpg'))
    print(f'--prune: moved {moved} files; {dst / "img"} now holds {n_main} images, '
          f'dropped frames are in {dropped}')


def class_weights(pix):
    freq = pix / max(pix.sum(), 1)
    w = 1.0 / np.log(1.02 + freq)
    w[pix == 0] = 0.0
    return np.clip(w / w[w > 0].mean(), 0, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='goose-dataset', help='dataset root with images/ and labels/')
    ap.add_argument('--dst', default=None, help='default: goose-ex-<long-side>-<scheme>, e.g. goose-ex-1280-v2')
    ap.add_argument('--scheme', default='v2', choices=sorted(SCHEMES),
                    help='v2 (default): 12 classes, asphalt/cobble -> road; v1: as in to12.py')
    ap.add_argument('--mapping', default='goose-dataset/goose_label_mapping.csv')
    ap.add_argument('--long-side', type=int, default=1280, help='long side after resizing')
    ap.add_argument('--jpeg-q', type=int, default=95)
    ap.add_argument('--keep', type=float, default=0.7, help='share of train frames to keep')
    ap.add_argument('--tau', type=float, default=None, help='fixed similarity threshold for train instead of --keep')
    ap.add_argument('--keep-val', type=float, default=1.0, help='share of val/test frames to keep (1.0 = all)')
    ap.add_argument('--rare-factor', type=float, default=0.3, help='threshold multiplier for frames with rare classes')
    ap.add_argument('--rare-min-frac', type=float, default=0.001, help='min. pixel share of rare classes for a frame to count as rare')
    ap.add_argument('--void-ignore', action='store_true', help='void -> 255 (ignored in loss and metrics)')
    ap.add_argument('--img-suffix', default=None,
                    help='comma-separated RGB file suffixes, e.g. "_windshield_vis,_camera_front"')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--prune', action='store_true',
                    help='move NOT selected frames from <dst> to <dst>_dropped (nothing is deleted)')
    ap.add_argument('--zip', action='store_true',
                    help='build <dst>.zip with SELECTED frames only (for upload to Kaggle/Colab)')
    ap.add_argument('--reselect', action='store_true', help='do not reprocess images, only redo the frame selection')
    a = ap.parse_args()
    if not (0 < a.keep <= 1 and 0 < a.keep_val <= 1 and 0 < a.rare_factor <= 1 and 0 <= a.rare_min_frac <= 1 and a.long_side > 0 and 1 <= a.jpeg_q <= 100 and a.workers > 0 and (a.tau is None or a.tau >= 0)):
        ap.error('Invalid selection or resize parameters')
    dst = Path(a.dst or f'goose-ex-{a.long_side}-{a.scheme}')
    if not a.reselect and ((dst / 'manifest_all.csv').exists() or (dst.parent / (dst.name + '_dropped')).exists()):
        ap.error('Output folder already exists: choose a new --dst or use --reselect')
    dst.mkdir(parents=True, exist_ok=True)
    feat_path = dst / 'features.npz'
    cfg_path = dst / 'prep_config.json'
    if a.reselect and cfg_path.exists():
        a.scheme = json.loads(cfg_path.read_text())['scheme']
    elif a.reselect:
        a.scheme = 'v1'
    scheme = SCHEMES[a.scheme]
    CLASSES = scheme['classes']
    NUM_CLASSES = len(CLASSES)
    rare_ids = [CLASSES.index(c) for c in scheme['rare']]
    print(f'Class scheme {a.scheme}: {NUM_CLASSES} classes -> {dst}')

    if not a.reselect:
        lut = build_lut(a.mapping, a.void_ignore, scheme)
        cfg_path.write_text(json.dumps(dict(scheme=a.scheme, void_ignore=a.void_ignore,
                                            long_side=a.long_side), indent=2))
        sfx = [x.strip() for x in a.img_suffix.split(',')] if a.img_suffix else None
        pairs, unmatched = find_pairs(a.src, sfx)
        print(f'Pairs found: {len(pairs)}, masks without an image: {unmatched}')
        if not pairs:
            raise SystemExit('No pairs found; expected images/<split>/<scenario> and labels/<split>/<scenario>')
        pp = pd.DataFrame(pairs)
        print('Frames per split/platform:', pp.groupby(['split', 'platform']).size().to_dict())
        print('Selected image suffixes:', pp.img_suffix.value_counts().to_dict())
        if (pp.n_cands > 1).any():
            print(f'Note: {(pp.n_cands > 1).sum()} masks have several candidate images; the RGB one was taken '
                  f'(see suffixes above). Use --img-suffix if the choice is wrong')
        rows, thumbs, hists = [], [], []
        jobs = [(p, str(dst), a.long_side, lut, a.jpeg_q, NUM_CLASSES) for p in pairs]
        with ProcessPoolExecutor(a.workers) as ex:
            for k, (p, r) in enumerate(zip(pairs, ex.map(process_one, jobs, chunksize=8))):
                if r is None or 'err' in r:
                    print('  skipped:', (r or {}).get('err', p['src_img']))
                    continue
                thumbs.append(r.pop('thumb'))
                hists.append(r.pop('hist'))
                rows.append({**{k2: p[k2] for k2 in ('split', 'scenario', 'platform', 'base', 'ts')}, **r})
                if (k + 1) % 500 == 0:
                    print(f'  {k + 1}/{len(pairs)}')
        df = pd.DataFrame(rows)
        thumbs, hists = np.stack(thumbs), np.stack(hists).astype(np.int64)
        np.savez_compressed(feat_path, thumbs=thumbs, hists=hists)
        df.to_csv(dst / 'manifest_all.csv', index=False)
        bad = df[df.raw_max >= 64]
        if len(bad):
            print(f'WARNING: {len(bad)} masks have ids >= 64 — wrong mapping table!')
    else:
        df = pd.read_csv(dst / 'manifest_all.csv')
        f = np.load(feat_path)
        thumbs, hists = f['thumbs'], f['hists']

    df = df.reset_index(drop=True)
    df['keep'] = False
    for split, g in df.groupby('split'):
        target = a.keep if split == 'train' else a.keep_val
        idx = g.index.to_numpy()
        sub = df.loc[idx].reset_index(drop=True)
        fixed = a.tau if split == 'train' else None
        if target >= 1.0 and fixed is None:
            df.loc[idx, 'keep'] = True
            continue
        tau = fixed if fixed is not None else tune_tau(sub, thumbs[idx], hists[idx], target, a.rare_factor, a.rare_min_frac, rare_ids)
        k = select(sub, thumbs[idx], hists[idx], tau, a.rare_factor, a.rare_min_frac, rare_ids)
        df.loc[idx, 'keep'] = k
        print(f'[{split}] similarity threshold tau={tau:.3f}: keeping {k.sum()}/{len(k)} ({k.mean():.0%})')

    for c in range(NUM_CLASSES):
        df[f'px_{CLASSES[c]}'] = hists[:, c]
    stats = {}
    print(f"\n{'class':<13}{'all,%':>9}{'kept,%':>11}{'frames with class (kept)':>28}")
    tr = df.split == 'train'
    all_pix = hists[tr.to_numpy()].sum(0)
    sel_pix = hists[(tr & df.keep).to_numpy()].sum(0)
    for c, name in enumerate(CLASSES):
        n_frames = int(((hists[:, c] > 0) & (tr & df.keep).to_numpy()).sum())
        print(f'{name:<13}{100 * all_pix[c] / max(all_pix.sum(), 1):>9.3f}'
              f'{100 * sel_pix[c] / max(sel_pix.sum(), 1):>11.3f}{n_frames:>28}')
    w = class_weights(sel_pix)
    stats = dict(classes=CLASSES, scheme=a.scheme, rare=scheme['rare'], ignore_index=IGNORE,
                 train_pixel_counts=sel_pix.tolist(), class_weights=w.round(4).tolist(),
                 n_train=int((tr & df.keep).sum()), n_by_split=df[df.keep].split.value_counts().to_dict())
    (dst / 'class_stats.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    for scen, g in df.groupby('scenario'):
        if g.split.nunique() < 2:
            continue
        rng = g.groupby('split').ts.agg(['min', 'max']).sort_values('min')
        overlap = (rng['min'].iloc[1:].to_numpy() < rng['max'].iloc[:-1].to_numpy()).any()
        if overlap:
            print(f'WARNING: {scen}: time ranges of different splits overlap -> possible leakage')

    df.drop(columns=[c for c in df.columns if c.startswith('px_')]).to_csv(dst / 'manifest_all.csv', index=False)
    df[df.keep].drop(columns='keep').to_csv(dst / 'manifest.csv', index=False)
    sizes = df.groupby(['w', 'h']).size().sort_values(ascending=False)
    print('\nSizes after resizing (w x h: frames):', dict(sizes.head(5)))
    print(f"Done: {dst / 'manifest.csv'}, {dst / 'class_stats.json'}")
    print(f'Selected frames: {int(df.keep.sum())} of {len(df)} '
          f'(per split: {df[df.keep].split.value_counts().to_dict()})')
    if a.reselect or a.prune:
        dropped = dst.parent / (dst.name + '_dropped')
        for _, r in df[df.keep].iterrows():
            for col in ('img', 'mask'):
                here, there = dst / r[col], dropped / r[col]
                if not here.exists() and there.exists():
                    here.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(there), str(here))
                if not here.exists():
                    raise SystemExit(f'Missing selected file: {here}; the full local dataset is required')
    if not a.prune:
        print(f'Note: {dst / "img"} holds ALL {len(df)} resized frames; '
              f'only those in manifest.csv are used. Run with --prune to keep only them in the folder.')
    else:
        sync_folders(dst, df)

    if a.zip:
        zpath = dst.with_suffix('.zip')
        kept = df[df.keep]
        with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_STORED) as z:
            for name in ('manifest.csv', 'manifest_all.csv', 'class_stats.json', 'features.npz'):
                z.write(dst / name, f'{dst.name}/{name}')
            if cfg_path.exists():
                z.write(cfg_path, f'{dst.name}/prep_config.json')
            for col in ('img', 'mask'):
                for rel in kept[col]:
                    z.write(dst / rel, f'{dst.name}/{rel}')
        print(f'Archive: {zpath} ({len(kept)} frames, {zpath.stat().st_size / 2**20:.0f} MB)')


if __name__ == '__main__':
    main()
