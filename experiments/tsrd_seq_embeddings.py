"""Diagnose the saved tsrd_seq test embeddings: separation inside a window and identity across windows.

For a fixed sample of test windows (seed 11) and every run with ``emb_test.npy``, plus the physical
features of M6 as a reference representation, this computes:

  within a window   1-NN and 5-NN label error (cosine), cosine silhouette by true emitter, alignment
                    (mean squared distance of same-emitter pairs on the unit sphere) and uniformity
                    (log mean exp(-2 d^2) over all pairs), following Wang & Isola (2020)
  globally          participation ratio of the embedding covariance: how many of the dimensions are used
  small emitters    emitters with fewer than 3 pulses in a window, and their share of pulses: HDBSCAN with
                    min_cluster_size 3 cannot give them a cluster of their own
  across windows    each emitter's unit-norm centroid in one window is matched to the nearest centroid in
                    another window of the same recording; the match rate and the same/different-emitter
                    ROC AUC say whether the embedding could carry identity from window to window (tracking)

It reads labels only to score; it does not cluster and does not change any run.

  PYTHONPATH=~/CAESAR ~/tdc_env/bin/python tsrd_seq_embeddings.py --modes scan stare --windows 2000
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path.home() / "tdc_runs" / "tsrd_seq"
BENCH = Path.home() / "tdc_runs" / "tsrd_benchmark"
PHYSICAL = "physical_M6"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


def _window_metrics(z: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import silhouette_score

    zu = _unit(z.astype(np.float64))
    sim = zu @ zu.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)[:, :5]
    nn_lab = y[order]
    err1 = float((nn_lab[:, 0] != y).mean())
    vote = np.array([np.bincount(r).argmax() for r in nn_lab])
    err5 = float((vote != y).mean())
    same = (y[:, None] == y[None, :]) & ~np.eye(len(y), dtype=bool)
    d2 = np.clip(2.0 - 2.0 * np.where(np.isfinite(sim), sim, 1.0), 0.0, 4.0)
    align = float(d2[same].mean()) if same.any() else float("nan")
    off = ~np.eye(len(y), dtype=bool)
    unif = float(np.log(np.exp(-2.0 * d2[off]).mean()))
    sil = float(silhouette_score(zu, y, metric="cosine")) if 1 < len(np.unique(y)) < len(y) else float("nan")
    counts = np.bincount(np.unique(y, return_inverse=True)[1])
    small = counts < 3
    return {"err1": err1, "err5": err5, "silhouette": sil, "alignment": align, "uniformity": unif,
            "n_emitters": int(len(counts)), "n_small": int(small.sum()),
            "small_pulse_share": float(counts[small].sum() / len(y))}


def _centroids(z: np.ndarray, y: np.ndarray, min_pulses: int = 5) -> dict:
    zu = _unit(z.astype(np.float64))
    out = {}
    for e in np.unique(y):
        m = y == e
        if m.sum() >= min_pulses:
            out[int(e)] = _unit(zu[m].mean(0))
    return out


def _cross_window(cents: list[dict], pairs: list[tuple[int, int]]) -> dict:
    from sklearn.metrics import roc_auc_score

    hits, total, scores, labels = 0, 0, [], []
    for a, b in pairs:
        ca, cb = cents[a], cents[b]
        shared = set(ca) & set(cb)
        if not shared or len(cb) < 2:
            continue
        keys_b = list(cb)
        mb = np.stack([cb[k] for k in keys_b])
        for e in ca:
            s = mb @ ca[e]
            scores.extend(s.tolist())
            labels.extend([int(k == e) for k in keys_b])
            if e in shared:
                total += 1
                hits += int(keys_b[int(np.argmax(s))] == e)
    auc = float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else float("nan")
    return {"xwin_match": hits / total if total else float("nan"), "xwin_auc": auc, "xwin_pairs": total}


def _pairs(windows, idx: np.ndarray, consecutive: bool) -> list[tuple[int, int]]:
    """Index pairs (into idx) of windows from the same recording: neighbours in time, else every 2nd later window."""
    pos = {int(w): k for k, w in enumerate(idx)}
    pairs = []
    by_file: dict[str, list[int]] = {}
    for w in idx:
        by_file.setdefault(windows.file.iloc[int(w)], []).append(int(w))
    for ws in by_file.values():
        ws.sort(key=lambda w: windows.start.iloc[w])
        step = 1 if consecutive else 2
        pairs += [(pos[ws[i]], pos[ws[i + step]]) for i in range(len(ws) - step)]
    return pairs


def _job(mode: str, run: str, idx: list[int]) -> dict:
    import pandas as pd

    lab = np.load(OUT / mode / "data" / "lab_test.npy", mmap_mode="r")
    if run == PHYSICAL:
        from tsrd_benchmark import transform

        stats = json.loads((BENCH / mode / "train_stats.json").read_text())
        stats = {k: np.asarray(v) if k in ("mean", "std") else v for k, v in stats.items()}
        raw = np.load(OUT / mode / "data" / "raw_test.npy", mmap_mode="r")
        get = lambda i: transform(np.asarray(raw[i]), "physical", stats)  # noqa: E731
    else:
        emb = np.load(OUT / mode / "runs" / run / "emb_test.npy", mmap_mode="r")
        get = lambda i: np.asarray(emb[i], dtype=np.float32)  # noqa: E731
    rows, cents, pooled = [], [], []
    for i in idx:
        z, y = get(i), np.asarray(lab[i])
        rows.append(_window_metrics(z, y))
        cents.append(_centroids(z, y))
        pooled.append(_unit(z[:: 16].astype(np.float64)))
    w = pd.read_csv(OUT / mode / "data" / "windows_test.csv")
    xw = _cross_window(cents, _pairs(w, np.asarray(idx), consecutive=(mode == "scan")))
    p = np.concatenate(pooled)
    ev = np.clip(np.linalg.eigvalsh(np.cov(p.T)), 0, None)
    d = pd.DataFrame(rows)
    return {"mode": mode, "run": run, "windows": len(idx),
            **{k: float(d[k].median()) for k in ("err1", "err5", "silhouette", "alignment", "uniformity")},
            "err1_mean": float(d.err1.mean()), "participation_ratio": float(ev.sum() ** 2 / (ev**2).sum()),
            "dims": int(p.shape[1]), "small_emitters_per_window": float(d.n_small.mean()),
            "small_pulse_share": float(d.small_pulse_share.mean()),
            "emitters_per_window": float(d.n_emitters.mean()), **xw}


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["scan", "stare"])
    ap.add_argument("--windows", type=int, default=2000, help="test windows sampled per mode (seed 11)")
    ap.add_argument("--runs", nargs="*", default=[], help="run directories (default: every run with emb_test.npy)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="embedding_diagnostics.csv", help="file name under each mode's eval/")
    args = ap.parse_args()
    for mode in args.modes:
        have = sorted(p.name for p in (OUT / mode / "runs").iterdir() if (p / "emb_test.npy").exists())
        # A named run trained for one mode only (e.g. the stare patience run) is skipped in the other mode.
        runs = [r for r in args.runs if r in have] if args.runs else have
        skipped = sorted(set(args.runs) - set(runs))
        if skipped:
            print(f"[{mode}] no embeddings for {skipped}; skipped", flush=True)
        runs = [*runs, PHYSICAL]
        n = len(np.load(OUT / mode / "data" / "lab_test.npy", mmap_mode="r"))
        rng = np.random.default_rng(11)
        if mode == "scan":  # whole consecutive stretches, so neighbouring windows exist for the identity test
            starts = np.sort(rng.choice(n - 8, args.windows // 8, replace=False))
            idx = sorted({int(s + k) for s in starts for k in range(8)})
        else:
            idx = sorted(rng.choice(n, args.windows, replace=False).tolist())
        with ProcessPoolExecutor(args.workers) as pool:
            res = list(pool.map(_job, [mode] * len(runs), runs, [idx] * len(runs)))
        df = pd.DataFrame(res).sort_values("err1")
        path = OUT / mode / "eval" / args.out
        df.to_csv(path, index=False)
        print(f"[{mode}] {len(idx)} windows -> {path}")
        print(df.drop(columns=["mode", "dims"]).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
