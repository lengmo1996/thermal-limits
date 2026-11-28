"""TIR diagnostic toolkit: per-object attributes + attribute-stratified evaluation.

  build : writes release/tir_diagnostic_v1/{kaist_test,flir_val,llvip_test}_attributes.json
  eval  : scores one detection file on a dataset and prints official + attribute-subset metrics

Attributes per GT (test annotations are used as released; nothing is modified). The released files
hold the annotation id and the fields in RELEASED; load_objects() adds image_id, category, bbox (xywh) and
ignore from the annotation file. Fields: height, size (sqrt area), local thermal contrast
z = (mean_in - mean_ring)/(std_ring + 1) on the gray image (ring = box expanded 50% per side
minus the box), polarity in {cold z<-.1, zero, warm_low .1-.5, warm_high >.5}, low_contrast
(z <= the dataset's person-z first quartile), plus dataset-specific fields: KAIST occlusion
(0/1/2), day/night, sequence; LLVIP filename prefix (provisional scene); KAIST audit label for the
60 audited test boxes; contrast_quartile (1-4, quartiles of z over all evaluated boxes).

Attribute subsets are scored Caltech-style: GTs outside the subset become ignore regions
(a detection overlapping one with IoF >= .5 is neither TP nor FP). Reported per subset: LAMR
(log-average miss rate over 9 FPPI points in [1e-2, 1]) and recall at FPPI = .1. Standard KAIST
subsets come from the official KAISTEval (projects/evaluation), so they match published numbers.
Detection input: KAIST txt (1-based image id, x, y, w, h, score), COCO json list, or npz
(boxes xyxy, scores, labels, image_ids) as cached by our tools.
"""
import os
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = Path(os.environ.get('TIR_DATA_ROOT', 'data'))
DS = dict(kaist=dict(ann=DATA/'kaist_dataset_coco/annotations/instances_val2017.json', img=DATA/'kaist_dataset_coco/val2017', cats={1: 'person'}),
          flir=dict(ann=DATA/'FLIR_COCO/annotations/instances_val2017.json', img=DATA/'FLIR_COCO/val2017', cats={1: 'person', 2: 'bicycle', 3: 'car'}),
          llvip=dict(ann=DATA/'LLVIP_coco/annotations/instances_val2017.json', img=DATA/'LLVIP_coco/val2017', cats={0: 'person'}),
          # official test files
          cvc14=dict(ann=DATA/'CVC-14_coco/annotations/instances_val2017.json', img=DATA/'CVC-14_coco/val2017', cats={1: 'person'}),
          scut=dict(ann=DATA/'SCUT_FIR_coco/annotations/scut_test_1x_class1.json', img=DATA/'SCUT_FIR_coco/val2017', cats={1: 'person'}))
OUT = REPO/'release/tir_diagnostic_v1'
FPPI_PTS = np.logspace(-2, 0, 9)
POLARITY = [(-1e9, -.1, 'cold'), (-.1, .1, 'zero'), (.1, .5, 'warm_low'), (.5, 1e9, 'warm_high')]


def local_contrast(gray, box):
    x0, y0, x1, y1 = box; h, w = gray.shape; bw, bh = x1-x0, y1-y0
    X0, Y0, X1, Y1 = int(max(0, x0-.5*bw)), int(max(0, y0-.5*bh)), int(min(w, x1+.5*bw)), int(min(h, y1+.5*bh))
    reg = gray[Y0:Y1, X0:X1].astype(float); m = np.zeros(reg.shape, bool)
    m[int(y0)-Y0:max(int(np.ceil(y1))-Y0, int(y0)-Y0+1), int(x0)-X0:max(int(np.ceil(x1))-X0, int(x0)-X0+1)] = True
    inner, ring = reg[m], reg[~m]
    return float((inner.mean()-ring.mean())/(ring.std()+1.)) if len(inner) and len(ring) >= 4 else None


def build(name):
    spec = DS[name]; j = json.loads(spec['ann'].read_text()); imgs = {im['id']: im for im in j['images']}
    audit = {}
    if name == 'kaist':   # map audited test boxes (image id + per-image person index, see diagnose tool) to annotation ids
        items = json.loads((REPO/'audit/kaist_visibility/items.json').read_text())['items']
        labels = json.loads((REPO/'audit/kaist_visibility/labels_human.json').read_text())['labels']
        per_img = {}
        for a in j['annotations']:
            if a['category_id'] in spec['cats']: per_img.setdefault(a['image_id'], []).append(a['id'])
        audit = {per_img[it['image']][it['gt_index']]: labels[it['id']] for it in items if it['split'] == 'test'}
    rows, cache = [], {}
    for a in sorted(j['annotations'], key=lambda a: (a['image_id'], a['id'])):
        if a['category_id'] not in spec['cats']: continue
        im = imgs[a['image_id']]
        if im['id'] not in cache: cache = {im['id']: cv2.imread(str(spec['img']/im['file_name']), cv2.IMREAD_GRAYSCALE)}
        x, y, w, h = a['bbox']; ign = bool(a.get('iscrowd', 0) or a.get('ignore', 0))
        z = None if ign else local_contrast(cache[im['id']], (x, y, x+w, y+h))
        r = dict(id=a['id'], image_id=a['image_id'], category=spec['cats'][a['category_id']], bbox=[x, y, w, h], ignore=ign,
                 height=h, size=float(np.sqrt(w*h)), z=z,
                 polarity=None if z is None else next(n for lo, hi, n in POLARITY if lo < z <= hi))
        if name == 'kaist':
            s = im['file_name'][:5]; r.update(occlusion=a.get('occlusion'), sequence=im['file_name'][:10],
                                           night=s in ('set09', 'set10', 'set11'), audit=audit.get(a['id']))
        if name == 'llvip': r.update(prefix=im['file_name'][:2])
        if name == 'cvc14': r.update(night=a.get('diurnal') == 1, occlusion=a.get('occlusion'))   # diurnal 1 = 22-23h recordings, 0 = 17h
        if name == 'scut': r.update(sequence=im['file_name'][:10], occlusion=a.get('occl'))
        rows.append(r)
    zs = np.array([r['z'] for r in rows if r['z'] is not None and r['category'] == 'person'])
    q1 = float(np.quantile(zs, .25))
    for r in rows: r['low_contrast'] = None if r['z'] is None else bool(r['z'] <= q1)
    OUT.mkdir(parents=True, exist_ok=True)
    split = 'val' if name == 'flir' else 'test'
    meta = dict(dataset=name, split=split, annotation_file=spec['ann'].name, n=len(rows), low_contrast_q1=q1,
                polarity_bins=[[lo, hi, n] for lo, hi, n in POLARITY], version='v1 (2026-10-12)')
    zq = np.array([r['z'] for r in rows if not r['ignore'] and r['z'] is not None])
    edges = np.quantile(zq, [.25, .5, .75])   # quartiles of signed z over all evaluated boxes (right-closed bins)
    for r in rows:
        r['contrast_quartile'] = None if r['ignore'] or r['z'] is None else int(np.digitize(r['z'], edges, right=True)) + 1
    meta.update(contrast_quartile_edges=edges.tolist(), annotation_sha256=hashlib.sha256(spec['ann'].read_bytes()).hexdigest(),
                fields=list(RELEASED))
    public = [{k: r[k] for k in RELEASED if k in r} for r in rows]
    (OUT/f'{name}_{split}_attributes.json').write_text(json.dumps(dict(meta=meta, objects=public)))
    print(name, meta)


# Released attribute records hold the fields in RELEASED (computed values plus the providers' occlusion, time-of-day
# and sequence labels). Image id, category, box and ignore flag are read from your copy of the annotation file.
RELEASED = ('id', 'height', 'size', 'z', 'polarity', 'contrast_quartile', 'low_contrast', 'occlusion', 'night', 'sequence', 'audit')


def load_objects(name):
    """Join the released attribute records with the provider's annotation file by annotation id.

    The stored box height and size are checked against the annotation file, so a different annotation version
    fails instead of silently mixing records."""
    spec = DS[name]; split = 'val' if name == 'flir' else 'test'
    rel = json.loads((OUT/f'{name}_{split}_attributes.json').read_text())
    digest = hashlib.sha256(spec['ann'].read_bytes()).hexdigest()
    if digest != rel['meta'].get('annotation_sha256'):
        print(f"warning: {spec['ann']} is not the annotation file used for the release "
              f"(sha256 {digest[:12]}..., expected {str(rel['meta'].get('annotation_sha256'))[:12]}...)", file=sys.stderr)
    stored = {o['id']: o for o in rel['objects']}
    j = json.loads(spec['ann'].read_text()); imgs = {im['id']: im for im in j['images']}
    rows = []
    for a in sorted(j['annotations'], key=lambda a: (a['image_id'], a['id'])):
        if a['category_id'] not in spec['cats']: continue
        s = stored.pop(a['id'], None)
        if s is None:
            raise ValueError(f"annotation {a['id']} of {spec['ann'].name} has no attribute record (other annotation version?)")
        x, y, w, h = a['bbox']
        if abs(s['height'] - h) > 1e-6 or abs(s['size'] - float(np.sqrt(w*h))) > 1e-6:
            raise ValueError(f"annotation {a['id']}: box does not match the released height/size (other annotation version?)")
        r = dict(id=a['id'], image_id=a['image_id'], category=spec['cats'][a['category_id']], bbox=[x, y, w, h],
                 ignore=bool(a.get('iscrowd', 0) or a.get('ignore', 0)))
        if name == 'llvip': r['prefix'] = imgs[a['image_id']]['file_name'][:2]
        r.update(s)
        rows.append(r)
    if stored: raise ValueError(f"{len(stored)} attribute records have no annotation in {spec['ann']}")
    return rows


# ---------------------------------------------------------------- evaluation
def load_dets(path, name):
    path = Path(path); cats = list(DS[name]['cats'])
    if path.suffix == '.npz':
        p = np.load(path)
        return [dict(image_id=int(i), category=DS[name]['cats'][cats[int(l)]], box=b.tolist(), score=float(s))
                for b, s, l, i in zip(p['boxes'], p['scores'], p['labels'], p['image_ids'])]
    if path.suffix == '.txt':   # KAIST benchmark format
        a = np.loadtxt(path, delimiter=',', ndmin=2)
        return [dict(image_id=int(r[0])-1, category='person', box=[r[1], r[2], r[1]+r[3], r[2]+r[4]], score=float(r[5])) for r in a]
    d = json.loads(path.read_text())
    return [dict(image_id=int(x['image_id']), category=DS[name]['cats'][x['category_id']],
                 box=[x['bbox'][0], x['bbox'][1], x['bbox'][0]+x['bbox'][2], x['bbox'][1]+x['bbox'][3]], score=float(x['score'])) for x in d]


def overlaps(d, g):
    lt = np.maximum(d[:, None, :2], g[None, :, :2]); rb = np.minimum(d[:, None, 2:], g[None, :, 2:])
    inter = np.clip(rb-lt, 0, None).prod(-1)
    ad = (d[:, 2]-d[:, 0])*(d[:, 3]-d[:, 1]); ag = (g[:, 2]-g[:, 0])*(g[:, 3]-g[:, 1])
    return inter/np.maximum(ad[:, None]+ag[None]-inter, 1e-9), inter/np.maximum(ad[:, None], 1e-9)


def subset_events(objs, dets, category, member, image_ids):
    """Caltech-style matching for one category; `member(o)` defines the subset. Matching does not
    depend on bootstrap weights, so it is done once: returns per-image (events, n_positive),
    events = [(score, is_tp, is_fp)]."""
    by_img_g, by_img_d = {}, {}
    for o in objs:
        if o['category'] == category: by_img_g.setdefault(o['image_id'], []).append(o)
    for d in dets:
        if d['category'] == category: by_img_d.setdefault(d['image_id'], []).append(d)
    per_image = {}
    for i in image_ids:
        g = by_img_g.get(i, []); dd = sorted(by_img_d.get(i, []), key=lambda d: -d['score'])
        pos = np.array([(not o['ignore']) and member(o) for o in g], bool)
        gb = np.array([[o['bbox'][0], o['bbox'][1], o['bbox'][0]+o['bbox'][2], o['bbox'][1]+o['bbox'][3]] for o in g]).reshape(-1, 4)
        ev = []
        if dd:
            db = np.array([d['box'] for d in dd])
            ov, iof = overlaps(db, gb) if len(gb) else (np.zeros((len(db), 0)),)*2
            taken = np.zeros(len(g), bool)
            for k, d in enumerate(dd):
                free = pos & ~taken
                if free.any() and ov[k, free].max() >= .5:
                    taken[np.where(free)[0][ov[k, free].argmax()]] = True; ev.append((d['score'], 1, 0)); continue
                if (~pos).any() and max(ov[k, ~pos].max(), iof[k, ~pos].max()) >= .5: continue
                ev.append((d['score'], 0, 1))
        per_image[i] = (np.array(ev, float).reshape(-1, 3), int(pos.sum()))
    return per_image


def curve(per_image, weights=None):
    w = weights or {}
    ev = [np.c_[e[:, 0], e[:, 1]*w.get(i, 1.), e[:, 2]*w.get(i, 1.)] for i, (e, _) in per_image.items() if w.get(i, 1.) and len(e)]
    npos = sum(n*w.get(i, 1.) for i, (_, n) in per_image.items())
    if npos == 0: return None
    ev = np.concatenate(ev) if ev else np.zeros((0, 3)); ev = ev[np.argsort(-ev[:, 0], kind='stable')]
    nimg = sum(w.get(i, 1.) for i in per_image)
    mr, fp = 1-np.cumsum(ev[:, 1])/npos, np.cumsum(ev[:, 2])/nimg
    def mr_at(f):
        k = np.searchsorted(fp, f, side='right')-1
        return 1. if k < 0 else float(mr[k])
    lamr = float(np.exp(np.mean(np.log(np.maximum([mr_at(f) for f in FPPI_PTS], 1e-10)))))
    return dict(LAMR=100*lamr, recall_at_fppi_0_1=1-mr_at(.1), n=float(npos))


def subset_curve(objs, dets, category, member, image_ids, weights=None):
    return curve(subset_events(objs, dets, category, member, image_ids), weights)


def kaist_official(dets):
    from projects.evaluation.functional import KAIST, KAISTEval
    from projects.evaluation.metrics.kaist_metrics import split_day_night
    with contextlib.redirect_stdout(io.StringIO()):
        gt = KAIST(str(DS['kaist']['ann'])); ids = gt.get_img_ids(); day, night = split_day_night(gt, ids)
        res = [dict(image_id=d['image_id'], category_id=1, bbox=[d['box'][0], d['box'][1], d['box'][2]-d['box'][0], d['box'][3]-d['box'][1]],
                    score=d['score']) for d in dets]
        e = KAISTEval(gt, gt.loadRes(res), 'bbox'); e.params.catIds = [1]
        e.params.allImgIds, e.params.dayImgIds, e.params.nightImgIds = ids, day, night
        e.evaluate(); e.accumulate(); e.summarize()
    names = ['all', 'day', 'night', 'reasonable', 'reasonable_day', 'reasonable_night', 'near', 'medium', 'far',
             'occ_none', 'occ_partial', 'occ_heavy']
    return {f'MR_{n}': 100*float(v) for n, v in zip(names, e.stats[:12])}


ATTR_SUBSETS = {
    'cold': lambda o: o['height'] >= 32 and o['polarity'] == 'cold',
    'zero': lambda o: o['height'] >= 32 and o['polarity'] == 'zero',
    'warm_low': lambda o: o['height'] >= 32 and o['polarity'] == 'warm_low',
    'warm_high': lambda o: o['height'] >= 32 and o['polarity'] == 'warm_high',
    'low_contrast': lambda o: o['height'] >= 32 and bool(o['low_contrast']),
    'size_lt16': lambda o: o['size'] < 16, 'size_16_32': lambda o: 16 <= o['size'] < 32,
    'size_32_64': lambda o: 32 <= o['size'] < 64, 'size_ge64': lambda o: o['size'] >= 64,
}


def evaluate(name, dets, objs=None, weights=None):
    objs = objs or load_objects(name)
    image_ids = [im['id'] for im in json.loads(DS[name]['ann'].read_text())['images']]
    out = kaist_official(dets) if name == 'kaist' and weights is None else {}
    for cat in DS[name]['cats'].values():
        for sub, member in ATTR_SUBSETS.items():
            r = subset_curve(objs, dets, cat, member, image_ids, weights)
            if r: out.update({f'{cat}/{sub}/{k}': v for k, v in r.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build'); b.add_argument('--datasets', nargs='+', default=['kaist', 'flir', 'llvip'])
    e = sub.add_parser('eval'); e.add_argument('dataset', choices=list(DS)); e.add_argument('detections')
    args = ap.parse_args()
    if args.cmd == 'build':
        for n in args.datasets: build(n)
    else:
        print(json.dumps({k: round(v, 4) for k, v in evaluate(args.dataset, load_dets(args.detections, args.dataset)).items()}, indent=1))


if __name__ == '__main__': main()
