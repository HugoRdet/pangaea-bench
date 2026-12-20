"""E2 error analysis: where do models differ? (no training; best-val checkpoints, test split)

For each run directory (the timestamped PANGAEA exp dir, or a parent holding one), rebuilds
the model and test loader from <exp>/configs/config.yaml exactly as run.py does, loads the
best checkpoint, runs the test-set inference of the E1 recipe (same inference mode, bf16) and
writes one JSON with:
  - confusion matrix, per-class IoU, mIoU (should match the run's [test] log);
  - object size split: GT connected components (8-connectivity) per class, binned by area
    in pixels; per bin: number of objects, pixel recall (TP / GT pixels) and mean
    per-object recall, plus the fraction of objects "found" (recall >= 0.5);
  - boundary split: distance of each valid pixel to the nearest GT label change
    (Euclidean, px), binned; per bin: pixel accuracy and a confusion matrix (-> mIoU).

  python scripts/e2/error_analysis.py --out DIR RUN [RUN ...]
Single GPU, no torch.distributed needed. Skips runs whose JSON already exists.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy import ndimage
from torch.utils.data import DataLoader

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pangaea.datasets.base import GeoFMDataset  # noqa: E402
from pangaea.engine.evaluator import Evaluator  # noqa: E402
from pangaea.utils.collate_fn import get_collate_fn  # noqa: E402
from pangaea.utils.utils import get_best_model_ckpt_path  # noqa: E402

SIZE_BINS = [0, 16, 64, 256, 1024, 4096, math.inf]  # object area, px
DIST_BINS = [0, 1.5, 3, 6, 12, 24, math.inf]  # distance to GT boundary, px (1.5 = touching)


def find_exp(run: pathlib.Path) -> pathlib.Path:
    if (run / "configs" / "config.yaml").exists():
        return run
    cands = sorted(p.parent.parent for p in run.glob("*/configs/config.yaml"))
    cands = [c for c in cands if get_best_model_ckpt_path(c)]
    if not cands:
        raise FileNotFoundError(f"no exp dir with a best checkpoint under {run}")
    return cands[-1]  # latest finished attempt


def boundary_distance(t: np.ndarray, ignore: int) -> np.ndarray:
    """Distance (px) of each pixel to the nearest pixel whose 3x3 neighbourhood holds another label."""
    pad = np.pad(t, 1, mode="edge")
    edge = np.zeros(t.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                nb = pad[1 + dy:1 + dy + t.shape[0], 1 + dx:1 + dx + t.shape[1]]
                edge |= (nb != t) & (nb != ignore) & (t != ignore)
    if not edge.any():
        return np.full(t.shape, np.inf, np.float32)
    return ndimage.distance_transform_edt(~edge).astype(np.float32)


def cm_add(cm, p, t, n):
    cm += np.bincount(p * n + t, minlength=n * n).reshape(n, n)  # rows pred, cols gt


def iou_from_cm(cm):
    inter = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, inter / union * 100, np.nan)
    return iou


def analyse(exp: pathlib.Path, device, batch_size=None):
    cfg = OmegaConf.load(exp / "configs" / "config.yaml")
    encoder = instantiate(cfg.encoder)
    model = instantiate(cfg.decoder, encoder=encoder).to(device)
    ckpt = get_best_model_ckpt_path(exp)
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(sd["model"] if "model" in sd else sd)
    model.eval()

    pre = instantiate(cfg.preprocessing.test, dataset_cfg=cfg.dataset, encoder_cfg=cfg.encoder, _recursive_=False)
    ds = GeoFMDataset(instantiate(cfg.dataset, split="test"), pre)
    loader = DataLoader(ds, batch_size=batch_size or cfg.test_batch_size, num_workers=cfg.test_num_workers,
                        shuffle=False, collate_fn=get_collate_fn(list(encoder.input_bands.keys())))
    ev = cfg.task.evaluator
    mode = ev.get("inference_mode", "sliding")
    prec = ev.get("precision", "fp32")
    dtype = {"bfp16": torch.bfloat16, "fp16": torch.float16}.get(prec)
    ignore = int(cfg.dataset.ignore_index)
    n = max(int(cfg.dataset.num_classes), 2)  # binary (1 logit) -> 2 classes
    classes = list(cfg.dataset.classes)
    ignore_lbl = ignore if ignore >= 0 else 255

    cm = np.zeros((n, n), np.int64)
    cm_dist = [np.zeros((n, n), np.int64) for _ in DIST_BINS[:-1]]
    # size: per class, per bin: [n_obj, gt_px, tp_px, sum_obj_recall, n_found]
    size = np.zeros((n, len(SIZE_BINS) - 1, 5), np.float64)
    struct = np.ones((3, 3), bool)
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for data in loader:
            img = {k: v.to(device) for k, v in data["image"].items()}
            target = data["target"]
            if mode == "sliding":
                logits = Evaluator.sliding_inference(model, img, encoder.input_size,
                                                     output_shape=target.shape[-2:],
                                                     max_batch=ev.get("sliding_inference_batch"))
            else:
                logits = model(img, output_shape=target.shape[-2:])
            if logits.shape[1] == 1:
                pred = (torch.sigmoid(logits.float()) > 0.5).long().squeeze(1)
            else:
                pred = logits.float().argmax(1)
            pred, target = pred.cpu().numpy(), target.numpy().astype(np.int64)
            for p, t in zip(pred, target):
                valid = t != ignore
                cm_add(cm, p[valid], t[valid], n)
                tt = np.where(valid, t, ignore_lbl)
                d = boundary_distance(tt, ignore_lbl)
                for b in range(len(DIST_BINS) - 1):
                    m = valid & (d >= DIST_BINS[b]) & (d < DIST_BINS[b + 1])
                    if m.any():
                        cm_add(cm_dist[b], p[m], t[m], n)
                for c in np.unique(t[valid]):
                    lab, k = ndimage.label(t == c, structure=struct)
                    if k == 0:
                        continue
                    areas = np.bincount(lab.ravel(), minlength=k + 1)[1:]
                    tps = np.bincount(lab.ravel(), weights=(p == c).ravel(), minlength=k + 1)[1:]
                    bins = np.digitize(areas, SIZE_BINS[1:-1], right=True)
                    rec = tps / areas
                    for b in range(len(SIZE_BINS) - 1):
                        sel = bins == b
                        if sel.any():
                            size[c, b] += [sel.sum(), areas[sel].sum(), tps[sel].sum(),
                                           rec[sel].sum(), (rec[sel] >= 0.5).sum()]
    iou = iou_from_cm(cm)
    present = cm.sum(0) > 0
    out = dict(
        exp=str(exp), ckpt=str(ckpt), dataset=cfg.dataset.dataset_name, encoder=OmegaConf.select(cfg, "encoder._target_"),
        classes=classes if len(classes) == n else [f"c{i}" for i in range(n)],
        miou=float(np.nanmean(iou[present])), iou=[None if np.isnan(x) else float(x) for x in iou],
        gt_px=cm.sum(0).tolist(), cm=cm.tolist(),
        size_bins=SIZE_BINS[:-1], size=size.tolist(),
        dist_bins=DIST_BINS[:-1],
        dist=[dict(px=int(c.sum()), acc=float(np.trace(c) / max(c.sum(), 1) * 100),
                   miou=float(np.nanmean(iou_from_cm(c)[c.sum(0) > 0])) if c.sum() else None,
                   iou=[None if np.isnan(x) else float(x) for x in iou_from_cm(c)]) for c in cm_dist],
        seconds=time.time() - t0,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    outdir = pathlib.Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.distributed.is_initialized():  # some PANGAEA code asks for the rank
        import os
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29533")
        os.environ.setdefault("RANK", "0"); os.environ.setdefault("LOCAL_RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    for r in a.runs:
        r = pathlib.Path(r)
        name = "__".join(r.parts[-2:])  # <dataset>__<encoder>_s<seed>
        dst = outdir / f"{name}.json"
        if dst.exists():
            print("skip", name, flush=True)
            continue
        try:
            res = analyse(find_exp(r), device, a.batch_size)
            dst.write_text(json.dumps(res))
            print(f"{name} mIoU {res['miou']:.2f} ({res['seconds']:.0f}s)", flush=True)
        except Exception as e:  # keep going over the other runs
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
