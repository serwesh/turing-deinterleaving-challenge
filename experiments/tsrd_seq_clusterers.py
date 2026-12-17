"""Clusterer comparison on the TSRD sequential window setup: agglomerative linkages, DBSCAN, HDBSCAN and OPTICS.

Same windows, embeddings and scoring as ``tsrd_seq.py eval``. Each 1,024-pulse window's saved encoder embedding is
clustered on its own and scored with the per-window V-measure, noise (label -1) counted as one cluster, as the
challenge's ``evaluate_labels`` does. The Euclidean families (Ward, HDBSCAN) read the saved embedding exactly as the
eval does; the cosine families read it scaled to unit length, which cosine distance ignores.

Families
  agglo_{average,single,complete,weighted}   cosine distance, cut at a distance threshold
  agglo_ward                                 Ward on the saved embedding (Euclidean), cut at a Ward height
  dbscan                                     cosine eps x min_samples (min_samples 1 equals single linkage)
  hdbscan                                    min_cluster_size x min_samples x eom/leaf, Euclidean on the saved
                                             embedding, as the eval's HDBSCAN
  optics_xi, optics_dbscan                   one OPTICS ordering per min_samples (cosine), xi or eps extraction
  *_absorb                                   the density families with every noise pulse given the label of its
                                             nearest clustered pulse (cosine)
  oracle_k_{average,ward}                    the tree cut into the true number of emitters: a ceiling on what any
                                             cut rule could get from that tree, never a deployable method

Stages (tdc_env, the eval's scikit-learn 1.9.1)
  tune   every configuration on the 1,500 validation windows of each mode -> tune_<mode>_<run>.parquet (the two grid
         extensions: --extend tune_ext / tune_ext2 -> tune_ext*_<mode>_<run>.parquet) + tune_stats.csv
  pick   each (mode, run, family)'s configuration with the best validation mean (the readout's rule) -> picks.json
  test   the picks on the test windows -> test_<mode>_<run>.parquet (one row per window x family, with seconds)
  summary  test readout and paired differences against agglo_average (file bootstrap) + tuning robustness
  breakdown  cluster counts (k-hat against k) per family, overall and by the number of emitters in the window
  switch   a deployable two-clusterer rule: windows whose average-linkage cut finds few clusters go to a second
           family instead, the threshold chosen on the validation windows, then scored once on test
  detail   recluster the test windows of the reference and pointwise runs at every pick: purity, and which emitters
           (by pulse count) each family recovers
It reads saved embeddings and labels only; nothing is trained or embedded.

  OMP_NUM_THREADS=1 ~/tdc_env/bin/python tsrd_seq_clusterers.py tune --workers 32
  OMP_NUM_THREADS=1 ~/tdc_env/bin/python tsrd_seq_clusterers.py pick
  OMP_NUM_THREADS=1 ~/tdc_env/bin/python tsrd_seq_clusterers.py test --workers 32
  OMP_NUM_THREADS=1 ~/tdc_env/bin/python tsrd_seq_clusterers.py summary   (then breakdown, switch, detail)
--families reruns only the named families in tune / test and replaces their rows in the stored files.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / "tdc_runs" / "tsrd_seq"
DEST = OUT / "clusterers_20261216"
RUNS = {
    "scan": ["lstm__supcon__s11_12k", "lstm__supcon", "lstm__triplet__s11_hinge_12k",
             "caesar_residual__semi_hard_instance"],
    "stare": ["lstm__supcon__s11_12k_p20", "lstm__supcon", "lstm__triplet__s11_hinge_12k",
              "caesar_residual__semi_hard_instance"],
}  # fmt: skip

GRID = {
    "agglo_average": [{"t": t} for t in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25,
                                         0.3, 0.4)],
    "agglo_single": [{"t": t} for t in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15,
                                        0.2)],
    "agglo_complete": [{"t": t} for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)],
    "agglo_weighted": [{"t": t} for t in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25,
                                          0.3, 0.4)],
    "agglo_ward": [{"t": t} for t in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)],
    "oracle_k_average": [{}],
    "oracle_k_ward": [{}],
    "dbscan": [{"eps": e, "ms": m} for e in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15,
                                             0.2, 0.3) for m in (1, 2, 3, 5)],
    "hdbscan": [{"mcs": c, "ms": s, "method": k} for c in (2, 3, 4, 5, 8) for s in (1, 2, 3, 5, None)
                for k in ("eom", "leaf")],
    "optics_xi": [{"ms": m, "xi": x} for m in (2, 3, 5, 10) for x in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)],
    "optics_dbscan": [{"ms": m, "eps": e} for m in (2, 3, 5, 10) for e in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
                                                                       0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)],
}  # fmt: skip
# The first tune put the best OPTICS-xi point on its grid's corner (min_samples 10, xi 0.2), so the grid was
# extended past it, with xi's own minimum cluster size (default: min_samples) also searched.
GRID["optics_xi"] += [{"ms": m, "xi": x, "mcs": c} for m in (10, 15, 20, 30) for x in (0.1, 0.2, 0.3, 0.4, 0.5)
                      for c in (2, m)]  # fmt: skip
# Second round, past the corners the first extension still hit: xi above 0.5, Ward above 5 and HDBSCAN's
# min_cluster_size above 8 (pointwise) and min_samples above 5 (triplet).
EXT2 = {
    "optics_xi": [{"ms": m, "xi": x, "mcs": 2} for m in (5, 10, 15) for x in (0.6, 0.7, 0.8, 0.9)],
    "agglo_ward": [{"t": t} for t in (7.5, 10.0, 15.0, 20.0)],
    "hdbscan": [{"mcs": c, "ms": s, "method": k} for c in (12, 16, 24) for s in (1, 2, 3, 5, None)
                for k in ("eom", "leaf")] + [{"mcs": c, "ms": s, "method": k} for c in (2, 3) for s in (8, 12)
                                             for k in ("eom", "leaf")],
}  # fmt: skip
EXTENSIONS = {"tune_ext": {"optics_xi": GRID["optics_xi"][24:]}, "tune_ext2": EXT2}
for _family, _cfgs in EXT2.items():
    GRID[_family] = GRID[_family] + _cfgs
ABSORBED = ("dbscan", "hdbscan", "optics_xi", "optics_dbscan")
FAMILIES = list(GRID) + [f"{f}_absorb" for f in ABSORBED]
LINKAGE = {"agglo_average": "average", "agglo_single": "single", "agglo_complete": "complete",
           "agglo_weighted": "weighted", "agglo_ward": "ward", "oracle_k_average": "average",
           "oracle_k_ward": "ward"}  # fmt: skip


def key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True)


class Window:
    """One window's shared work (unit vectors, distances, trees, OPTICS orderings), timed once each.

    ``x`` is the saved embedding as the eval reads it (float16 on disk, so a re-normalised copy would move HDBSCAN's
    near-ties in about 2% of windows; triplet runs are not unit length at all); ``e`` is its unit-length copy.
    """

    def __init__(self, emb: np.ndarray):
        self.x = np.asarray(emb, dtype=np.float64)
        self.e = self.x / np.clip(np.linalg.norm(self.x, axis=1, keepdims=True), 1e-12, None)
        self._d = self._D = None
        self._trees, self._optics = {}, {}
        self.cost = {}  # seconds of each shared piece

    def timed(self, name, fn):
        t = time.perf_counter()
        value = fn()
        self.cost[name] = time.perf_counter() - t
        return value

    @property
    def d(self):
        if self._d is None:
            from scipy.spatial.distance import pdist

            self._d = self.timed("pdist", lambda: np.clip(pdist(self.e, "cosine"), 0.0, None))
        return self._d

    @property
    def D(self):
        if self._D is None:
            from scipy.spatial.distance import squareform

            d = self.d
            self._D = self.timed("square", lambda: squareform(d))
        return self._D

    def tree(self, method: str):
        if method not in self._trees:
            from scipy.cluster.hierarchy import linkage

            if method == "ward":
                self._trees[method] = self.timed("tree_ward", lambda: linkage(self.x, "ward"))
            else:
                d = self.d
                self._trees[method] = self.timed(f"tree_{method}", lambda: linkage(d, method))
        return self._trees[method]

    def tree_cost(self, method: str) -> float:
        return self.cost[f"tree_{method}"] + (0.0 if method == "ward" else self.cost["pdist"])

    def optics(self, ms: int):
        if ms not in self._optics:
            D = self.D
            self._optics[ms] = self.timed(f"optics_{ms}", lambda: optics_ordering(D, ms))
        return self._optics[ms]

    def absorb(self, labels: np.ndarray) -> np.ndarray:
        noise = labels == -1
        if not noise.any() or noise.all():
            return labels
        D = self.D
        out = labels.copy()
        out[noise] = labels[~noise][D[np.ix_(np.flatnonzero(noise), np.flatnonzero(~noise))].argmin(1)]
        return out


class Ordering:
    """The fitted attributes ``cluster_optics_xi`` / ``cluster_optics_dbscan`` read from an OPTICS model."""

    def __init__(self, reachability, predecessor, ordering, core_distances):
        self.reachability_, self.predecessor_ = reachability, predecessor
        self.ordering_, self.core_distances_ = ordering, core_distances


def optics_ordering(D: np.ndarray, ms: int) -> Ordering:
    """scikit-learn 1.9.1's OPTICS ordering (max_eps = inf, precomputed distances) in vectorised NumPy.

    The same core distances (the ms-th nearest distance, the point itself included), the same rounding, the same
    tie rule (the unprocessed point of lowest reachability, lowest index first) and the same strict-improvement
    update; scikit-learn's version spends ~0.65 s per 1,024-pulse window in per-point Python overhead.
    ``check_optics`` compares the two on real windows.
    """

    n = len(D)
    precision = np.finfo(np.float64).precision
    core = np.around(np.partition(D, ms - 1, axis=1)[:, ms - 1], decimals=precision)
    reach = np.full(n, np.inf)
    pred = np.full(n, -1, dtype=int)
    order = np.empty(n, dtype=int)
    pending = np.ones(n, dtype=bool)
    cand = reach.copy()  # reachability of unprocessed points, NaN once processed
    for k in range(n):
        point = int(np.nanargmin(cand))
        pending[point] = False
        cand[point] = np.nan
        order[k] = point
        if np.isfinite(core[point]):
            idx = np.flatnonzero(pending)
            rd = np.around(np.maximum(D[point, idx], core[point]), decimals=precision)
            better = rd < reach[idx]
            upd = idx[better]
            reach[upd] = rd[better]
            pred[upd] = point
            cand[upd] = rd[better]
    return Ordering(reach, pred, order, core)


def label(w: Window, family: str, cfg: dict, k_true: int) -> tuple[np.ndarray, float]:
    """Labels of one configuration and the seconds it would take from the raw embedding."""

    from scipy.cluster.hierarchy import fcluster

    base = family.removesuffix("_absorb")
    if base in LINKAGE:
        method = LINKAGE[base]
        Z = w.tree(method)
        t = time.perf_counter()
        if base.startswith("oracle_k"):
            lab = fcluster(Z, t=k_true, criterion="maxclust") - 1
        else:
            lab = fcluster(Z, t=cfg["t"], criterion="distance") - 1
        return lab, w.tree_cost(method) + time.perf_counter() - t
    if base == "dbscan":
        from sklearn.cluster import DBSCAN

        D = w.D
        t = time.perf_counter()
        lab = DBSCAN(eps=cfg["eps"], min_samples=cfg["ms"], metric="precomputed").fit_predict(D)
        sec = w.cost["pdist"] + w.cost["square"] + time.perf_counter() - t
    elif base == "hdbscan":
        from sklearn.cluster import HDBSCAN

        t = time.perf_counter()
        lab = HDBSCAN(min_cluster_size=cfg["mcs"], min_samples=cfg["ms"], cluster_selection_method=cfg["method"],
                      copy=True).fit_predict(w.x)  # fmt: skip
        sec = time.perf_counter() - t
    elif base in ("optics_xi", "optics_dbscan"):
        from sklearn.cluster import cluster_optics_dbscan, cluster_optics_xi

        o = w.optics(cfg["ms"])
        t = time.perf_counter()
        if base == "optics_xi":
            lab = cluster_optics_xi(reachability=o.reachability_, predecessor=o.predecessor_, ordering=o.ordering_,
                                    min_samples=cfg["ms"], xi=cfg["xi"], min_cluster_size=cfg.get("mcs"))[0]  # fmt: skip
        else:
            lab = cluster_optics_dbscan(reachability=o.reachability_, core_distances=o.core_distances_,
                                        ordering=o.ordering_, eps=cfg["eps"])  # fmt: skip
        sec = w.cost["pdist"] + w.cost["square"] + w.cost[f"optics_{cfg['ms']}"] + time.perf_counter() - t
    else:
        raise ValueError(family)
    if family.endswith("_absorb"):
        t = time.perf_counter()
        lab = w.absorb(lab)
        sec += time.perf_counter() - t
        if base == "hdbscan":  # absorption needs the cosine distances HDBSCAN itself never computes
            sec += w.cost["pdist"] + w.cost["square"]
    return lab, sec


def score(y: np.ndarray, lab: np.ndarray) -> tuple[float, float, float]:
    """Homogeneity, completeness and V-measure (beta 1), identical to scikit-learn's, without its input checks."""

    n = len(y)
    _, yi = np.unique(y, return_inverse=True)
    _, li = np.unique(lab, return_inverse=True)
    ny, nl = yi.max() + 1, li.max() + 1
    cont = np.bincount(yi * nl + li, minlength=ny * nl).reshape(ny, nl).astype(np.float64)
    a, b = cont.sum(1), cont.sum(0)

    def entropy(counts):
        p = counts[counts > 0] / n
        return float(-(p * np.log(p)).sum())

    h_c, h_k = entropy(a), entropy(b)
    nz = cont > 0
    rows, cols = np.nonzero(nz)
    v = cont[nz]
    h_c_given_k = float(-(v / n * np.log(v / b[cols])).sum())
    h_k_given_c = float(-(v / n * np.log(v / a[rows])).sum())
    h = 1.0 if h_c == 0 else 1.0 - h_c_given_k / h_c
    c = 1.0 if h_k == 0 else 1.0 - h_k_given_c / h_k
    vm = 0.0 if h + c == 0 else 2.0 * h * c / (h + c)
    return h, c, vm


def _job(mode: str, run: str, split: str, lo: int, hi: int, plan: dict[str, list[dict]]) -> list[tuple]:
    emb = np.load(OUT / mode / "runs" / run / f"emb_{split}.npy", mmap_mode="r")
    labs = np.load(OUT / mode / "data" / f"lab_{split}.npy", mmap_mode="r")
    rows = []
    for i in range(lo, hi):
        y = np.asarray(labs[i])
        k_true = len(np.unique(y))
        w = Window(emb[i])
        w.d  # noqa: B018 -- the distances are shared by every cosine family; time them once
        w.D  # noqa: B018
        for family, cfgs in plan.items():
            for cfg in cfgs:
                lab, sec = label(w, family, cfg, k_true)
                h, c, v = score(y, lab)
                clustered = lab[lab != -1]
                rows.append((family, key(cfg), i, v, h, c, k_true, len(np.unique(clustered)),
                             float((lab == -1).mean()), sec))  # fmt: skip
    return rows


COLUMNS = ["family", "cfg", "i", "v", "h", "c", "k", "khat", "noise", "sec"]


def _pool(jobs, workers: int):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = []
    with ProcessPoolExecutor(workers) as pool:
        futs = [pool.submit(_job, *j) for j in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            out.extend(fut.result())
            if n % max(1, len(futs) // 20) == 0:
                print(f"  {n}/{len(futs)} chunks", flush=True)
    return out


def tune(args) -> None:
    import pandas as pd

    if args.extend:  # only the configurations one extension round added
        ext = EXTENSIONS[args.extend]
        plan = {f: ext[f.removesuffix("_absorb")] for f in FAMILIES if f.removesuffix("_absorb") in ext}
    else:  # the first grid, before any extension
        added = {key(c) for e in EXTENSIONS.values() for cfgs in e.values() for c in cfgs}
        plan = {f: [c for c in GRID[f.removesuffix("_absorb")] if key(c) not in added] for f in FAMILIES}
    redo = set(args.families or ())
    if redo:
        plan = {f: cfgs for f, cfgs in plan.items() if f in redo}
    tag = args.extend or "tune"
    DEST.mkdir(parents=True, exist_ok=True)
    stats = []
    for mode in args.modes:
        n = len(np.load(OUT / mode / "data" / "lab_tune.npy", mmap_mode="r"))
        frames = []
        for run in RUNS[mode]:
            for other in ("tune", *EXTENSIONS):
                if other != tag and (DEST / f"{other}_{mode}_{run}.parquet").exists():
                    frames.append(pd.read_parquet(DEST / f"{other}_{mode}_{run}.parquet"))
            path = DEST / f"{tag}_{mode}_{run}.parquet"
            old = pd.read_parquet(path) if path.exists() else None
            if old is not None and not (redo and plan):
                frames.append(old)
                continue
            if old is None and redo:
                msg = f"--families replaces rows of an existing file; {path.name} does not exist"
                raise SystemExit(msg)
            t = time.time()
            print(f"[{mode}] {run}: {sum(map(len, plan.values()))} configs x {n} windows", flush=True)
            rows = _pool([(mode, run, "tune", lo, min(lo + args.chunk, n), plan) for lo in range(0, n, args.chunk)],
                         args.workers)  # fmt: skip
            d = pd.DataFrame(rows, columns=COLUMNS).assign(mode=mode, run=run)
            if old is not None:
                d = pd.concat([old[~old.family.isin(plan)], d], ignore_index=True)
            d.to_parquet(path, index=False)
            frames.append(d)
            print(f"[{mode}] {run}: {time.time() - t:.0f} s", flush=True)
        d = pd.concat(frames, ignore_index=True)
        d = d.assign(ratio=d.khat / d.k, exact_k=(d.khat == d.k).astype(float), failing=(d.v < 0.9).astype(float))
        stats.append(d.groupby(["mode", "run", "family", "cfg"]).agg(
            median_v=("v", "median"), mean_v=("v", "mean"), fail=("failing", "mean"), ratio=("ratio", "mean"),
            exact_k=("exact_k", "mean"), noise=("noise", "mean"), sec=("sec", "median")).reset_index())  # fmt: skip
    pd.concat(stats).to_csv(DEST / "tune_stats.csv", index=False)


def pick(args) -> None:
    import pandas as pd

    s = pd.read_csv(DEST / "tune_stats.csv")
    picks = {}
    for (mode, run, family), g in s.groupby(["mode", "run", "family"]):
        best = g.sort_values(["mean_v", "median_v"], ascending=False).iloc[0]
        by_median = g.sort_values(["median_v", "mean_v"], ascending=False).iloc[0]
        picks.setdefault(mode, {}).setdefault(run, {})[family] = {
            "cfg": json.loads(best.cfg), "val_mean_v": best.mean_v, "val_median_v": best.median_v,
            "val_fail": best.fail, "median_rule_cfg": json.loads(by_median.cfg)}  # fmt: skip
    (DEST / "picks.json").write_text(json.dumps(picks, indent=1))
    print(json.dumps({m: {r: {f: p["cfg"] for f, p in v.items()} for r, v in runs.items()} for m, runs in picks.items()},
                     indent=1)[:4000])  # fmt: skip


def test(args) -> None:
    import pandas as pd

    picks = json.loads((DEST / "picks.json").read_text())
    redo = set(args.families or ())
    for mode in args.modes:
        n = len(np.load(OUT / mode / "data" / "lab_test.npy", mmap_mode="r"))
        for run in RUNS[mode]:
            path = DEST / f"test_{mode}_{run}.parquet"
            old = pd.read_parquet(path) if path.exists() else None
            if old is not None and not redo:
                continue
            if old is None and redo:
                msg = f"--families replaces rows of an existing file; {path.name} does not exist"
                raise SystemExit(msg)
            plan = {f: [p["cfg"]] for f, p in picks[mode][run].items() if not redo or f in redo}
            t = time.time()
            print(f"[{mode}] {run}: {len(plan)} families x {n} test windows", flush=True)
            rows = _pool([(mode, run, "test", lo, min(lo + args.chunk, n), plan) for lo in range(0, n, args.chunk)],
                         args.workers)  # fmt: skip
            d = pd.DataFrame(rows, columns=COLUMNS).assign(mode=mode, run=run)
            if old is not None:
                d = pd.concat([old[~old.family.isin(plan)], d], ignore_index=True)
            d.to_parquet(path, index=False)
            print(f"[{mode}] {run}: {time.time() - t:.0f} s", flush=True)


B = 1000


def _boot_groups(files) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """B resamples of the recordings (files), as window-index arrays; windows of one file are not independent."""

    groups = [np.flatnonzero(files == f) for f in np.unique(files)]
    rng = np.random.default_rng(0)
    return groups, [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]


def summary(args) -> None:
    """Test readout per (mode, run, family) and paired differences against agglo_average, file-bootstrap 95%."""

    import pandas as pd

    picks = json.loads((DEST / "picks.json").read_text())
    tune_stats = pd.read_csv(DEST / "tune_stats.csv")
    rows, pairs, robust = [], [], []
    for mode in args.modes:
        files = pd.read_csv(OUT / mode / "data" / "windows_test.csv").file.to_numpy()
        _, picks_idx = _boot_groups(files)
        for run in RUNS[mode]:
            path = DEST / f"test_{mode}_{run}.parquet"
            if not path.exists():
                continue
            d = pd.read_parquet(path)
            wide = {f: g.set_index("i").sort_index() for f, g in d.groupby("family")}
            ref = wide["agglo_average"]
            for family, g in wide.items():
                v = g.v.to_numpy()
                fail = (v < 0.9).astype(float)
                bm = np.array([v[i].mean() for i in picks_idx])
                bf = np.array([fail[i].mean() for i in picks_idx])
                bmed = np.array([np.median(v[i]) for i in picks_idx])
                p = picks[mode][run][family]
                rows.append({"mode": mode, "run": run, "family": family, "cfg": json.dumps(p["cfg"]),
                             "val_mean": p["val_mean_v"], "median": float(np.median(v)),
                             "median_lo": np.percentile(bmed, 2.5), "median_hi": np.percentile(bmed, 97.5),
                             "mean": v.mean(), "mean_lo": np.percentile(bm, 2.5), "mean_hi": np.percentile(bm, 97.5),
                             "fail": fail.mean(), "fail_lo": np.percentile(bf, 2.5), "fail_hi": np.percentile(bf, 97.5),
                             "homogeneity": g.h.mean(), "completeness": g.c.mean(),
                             "ratio": float((g.khat / g.k).mean()), "exact_k": float((g.khat == g.k).mean()),
                             "noise": g.noise.mean(), "sec_median": g.sec.median(), "sec_p95": g.sec.quantile(0.95),
                             "windows": len(g)})  # fmt: skip
                if family == "agglo_average":
                    continue
                dv = v - ref.v.to_numpy()
                dfail = fail - (ref.v.to_numpy() < 0.9)
                rv = ref.v.to_numpy()
                bdm = np.array([dv[i].mean() for i in picks_idx])
                bdf = np.array([dfail[i].mean() for i in picks_idx])
                bdmed = np.array([np.median(v[i]) - np.median(rv[i]) for i in picks_idx])
                pairs.append({"mode": mode, "run": run, "family": family, "d_median": float(np.median(v) - np.median(rv)),
                              "d_median_lo": np.percentile(bdmed, 2.5), "d_median_hi": np.percentile(bdmed, 97.5),
                              "d_mean": dv.mean(), "d_mean_lo": np.percentile(bdm, 2.5), "d_mean_hi": np.percentile(bdm, 97.5),
                              "d_fail": dfail.mean(), "d_fail_lo": np.percentile(bdf, 2.5), "d_fail_hi": np.percentile(bdf, 97.5),
                              "better_windows": int((dv > 1e-9).sum()), "worse_windows": int((dv < -1e-9).sum())})  # fmt: skip
            print(f"[{mode}] {run}: summarised", flush=True)
        t = tune_stats[tune_stats["mode"] == mode]
        for (run, family), g in t.groupby(["run", "family"]):
            best = g.mean_v.max()
            robust.append({"mode": mode, "run": run, "family": family, "configs": len(g), "val_best_mean": best,
                           "within_0.002": int((g.mean_v >= best - 0.002).sum()),
                           "within_0.01": int((g.mean_v >= best - 0.01).sum())})  # fmt: skip
    pd.DataFrame(rows).to_csv(DEST / "test_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(DEST / "test_pairs_vs_average.csv", index=False)
    pd.DataFrame(robust).to_csv(DEST / "tune_robustness.csv", index=False)


K_BINS = [(2, 5), (6, 10), (11, 20), (21, 30), (31, 1024)]  # the cluster-count readout's bins
SIZE_BINS = [(1, 1), (2, 2), (3, 9), (10, 99), (100, 1024)]


def _bin_name(lo: int, hi: int) -> str:
    return f"{lo}+" if hi >= 1024 else (str(lo) if lo == hi else f"{lo}-{hi}")


def breakdown(args) -> None:
    """k-hat against k per (mode, run, family): overall with a file-bootstrap interval on the exact share, and by k."""

    import pandas as pd

    counts, by_k = [], []
    for mode in args.modes:
        files = pd.read_csv(OUT / mode / "data" / "windows_test.csv").file.to_numpy()
        _, boot = _boot_groups(files)
        for run in RUNS[mode]:
            d = pd.read_parquet(DEST / f"test_{mode}_{run}.parquet")
            for family, unsorted in d.groupby("family"):
                g = unsorted.sort_values("i")
                k, khat, v = g.k.to_numpy(), g.khat.to_numpy(), g.v.to_numpy()
                exact = (khat == k).astype(float)
                be = np.array([exact[b].mean() for b in boot])
                counts.append({"mode": mode, "run": run, "family": family, "ratio": float((khat / k).mean()),
                               "median_ratio": float(np.median(khat / k)), "exact": exact.mean(),
                               "exact_lo": np.percentile(be, 2.5), "exact_hi": np.percentile(be, 97.5),
                               "over": float((khat > k).mean()), "under": float((khat < k).mean()),
                               "abs_miss": float(np.abs(khat - k).mean()), "noise": g.noise.mean(),
                               "windows_all_noise": float((khat == 0).mean())})  # fmt: skip
                for lo, hi in K_BINS:
                    sel = (k >= lo) & (k <= hi)
                    if not sel.any():
                        continue
                    by_k.append({"mode": mode, "run": run, "family": family, "k_bin": _bin_name(lo, hi),
                                 "windows": int(sel.sum()), "mean_v": v[sel].mean(), "fail": (v[sel] < 0.9).mean(),
                                 "ratio": float((khat[sel] / k[sel]).mean()), "exact": exact[sel].mean(),
                                 "over": float((khat[sel] > k[sel]).mean()),
                                 "under": float((khat[sel] < k[sel]).mean())})  # fmt: skip
    pd.DataFrame(counts).to_csv(DEST / "test_counts.csv", index=False)
    pd.DataFrame(by_k).to_csv(DEST / "test_by_k.csv", index=False)


SWITCH_TO = ("agglo_single", "optics_dbscan")
SWITCH_K = list(range(31))  # 0: never switch


def _pick_rows(d, family: str, cfg: dict):
    g = d[(d.family == family) & (d.cfg == key(cfg))].sort_values("i")
    return g.v.to_numpy(), g.khat.to_numpy()


def switch(args) -> None:
    """Windows where average linkage finds at most K clusters go to a second family; K chosen on validation."""

    import pandas as pd

    picks = json.loads((DEST / "picks.json").read_text())
    rows = []
    for mode in args.modes:
        files = pd.read_csv(OUT / mode / "data" / "windows_test.csv").file.to_numpy()
        _, boot = _boot_groups(files)
        for run in RUNS[mode]:
            p = picks[mode][run]
            tune_d = pd.concat([pd.read_parquet(DEST / f"{tag}_{mode}_{run}.parquet")
                                for tag in ("tune", *EXTENSIONS) if (DEST / f"{tag}_{mode}_{run}.parquet").exists()])  # fmt: skip
            test_d = pd.read_parquet(DEST / f"test_{mode}_{run}.parquet")
            va, vk = _pick_rows(tune_d, "agglo_average", p["agglo_average"]["cfg"])
            ta, tk = _pick_rows(test_d, "agglo_average", p["agglo_average"]["cfg"])
            for other in SWITCH_TO:
                vb, _ = _pick_rows(tune_d, other, p[other]["cfg"])
                tb, _ = _pick_rows(test_d, other, p[other]["cfg"])
                val = [np.where(vk <= K, vb, va).mean() for K in SWITCH_K]
                best = SWITCH_K[int(np.argmax(val))]  # the first (smallest) K among equals
                mixed = np.where(tk <= best, tb, ta)
                dv = mixed - ta
                dfail = (mixed < 0.9).astype(float) - (ta < 0.9)
                bdm = np.array([dv[b].mean() for b in boot])
                bdf = np.array([dfail[b].mean() for b in boot])
                rows.append({"mode": mode, "run": run, "switch_to": other, "other_cfg": json.dumps(p[other]["cfg"]),
                             "K": best, "val_gain": val[SWITCH_K.index(best)] - val[0],
                             "test_switched": float((tk <= best).mean()), "test_mean": mixed.mean(),
                             "test_fail": (mixed < 0.9).mean(), "d_mean": dv.mean(),
                             "d_mean_lo": np.percentile(bdm, 2.5), "d_mean_hi": np.percentile(bdm, 97.5),
                             "d_fail": dfail.mean(), "d_fail_lo": np.percentile(bdf, 2.5),
                             "d_fail_hi": np.percentile(bdf, 97.5),
                             "per_window_best_gain": float(np.maximum(ta, tb).mean() - ta.mean())})  # fmt: skip
            print(f"[{mode}] {run}: switch rule scored", flush=True)
    pd.DataFrame(rows).to_csv(DEST / "test_switch.csv", index=False)


def _detail_job(mode: str, run: str, lo: int, hi: int, plan: dict[str, list[dict]]) -> tuple[list, dict]:
    emb = np.load(OUT / mode / "runs" / run / "emb_test.npy", mmap_mode="r")
    labs = np.load(OUT / mode / "data" / "lab_test.npy", mmap_mode="r")
    rows, sizes = [], {}
    for i in range(lo, hi):
        y = np.asarray(labs[i])
        _, yi = np.unique(y, return_inverse=True)
        w = Window(emb[i])
        for family, cfgs in plan.items():
            lab, _ = label(w, family, cfgs[0], yi.max() + 1)
            noise = lab == -1
            p = np.where(noise, lab.max() + 1 + np.cumsum(noise), lab)  # a noise pulse is a cluster of its own
            _, pi = np.unique(p, return_inverse=True)
            m = np.zeros((yi.max() + 1, pi.max() + 1), np.int64)
            np.add.at(m, (yi, pi), 1)
            n_e, n_c = m.sum(1), m.sum(0)
            best = m.argmax(1)
            hit = m[np.arange(len(n_e)), best]
            rec = (hit * 2 >= n_e) & (hit * 2 >= n_c[best])  # most of the emitter, and most of that cluster
            real = np.unique(pi[~noise])  # clusters the clusterer formed, noise pulses excluded
            for b, (s0, s1) in enumerate(SIZE_BINS):
                sel = (n_e >= s0) & (n_e <= s1)
                cell = sizes.setdefault((family, b), [0, 0])
                cell[0] += int(sel.sum())
                cell[1] += int((sel & rec).sum())
            rows.append((family, i, len(real), int((n_e >= 3).sum()), int((n_c[real] >= 3).sum()),
                         m.max(0).sum() / len(y), m.max(1).sum() / len(y), rec.mean(),
                         rec[n_e >= 3].mean() if (n_e >= 3).any() else np.nan, rec[n_e <= 2].mean()
                         if (n_e <= 2).any() else np.nan))  # fmt: skip
    return rows, sizes


def detail(args) -> None:
    """Purity, emitter recovery by pulse count and exact counts over groups of 3+ pulses, every family's pick."""

    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    picks = json.loads((DEST / "picks.json").read_text())
    summary_rows, size_rows = [], []
    for mode in args.modes:
        files = pd.read_csv(OUT / mode / "data" / "windows_test.csv").file.to_numpy()
        _, boot = _boot_groups(files)
        n = len(np.load(OUT / mode / "data" / "lab_test.npy", mmap_mode="r"))
        for run in (RUNS[mode][0], RUNS[mode][-1]):  # the reference and the pointwise model
            plan = {f: [p["cfg"]] for f, p in picks[mode][run].items()}
            t = time.time()
            rows, sizes = [], {}
            with ProcessPoolExecutor(args.workers) as pool:
                futs = [pool.submit(_detail_job, mode, run, lo, min(lo + args.chunk, n), plan)
                        for lo in range(0, n, args.chunk)]  # fmt: skip
                for fut in futs:
                    r, s_ = fut.result()
                    rows.extend(r)
                    for cell, (e, rec) in s_.items():
                        acc = sizes.setdefault(cell, [0, 0])
                        acc[0] += e
                        acc[1] += rec
            d = pd.DataFrame(rows, columns=["family", "i", "khat", "k3", "khat3", "purity", "inverse_purity",
                                            "recovered", "recovered3", "recovered12"])  # fmt: skip
            scored = pd.read_parquet(DEST / f"test_{mode}_{run}.parquet")[["family", "i", "khat"]]
            same = d.merge(scored, on=["family", "i"], suffixes=("", "_scored"))
            agree = float((same.khat == same.khat_scored).mean())
            print(f"[{mode}] {run}: {time.time() - t:.0f} s, cluster counts reproduce the scored ones in "
                  f"{agree:.4%} of window x family rows", flush=True)  # fmt: skip
            d.to_parquet(DEST / f"detail_{mode}_{run}.parquet", index=False)
            for family, unsorted in d.groupby("family"):
                g = unsorted.sort_values("i")
                ex3 = (g.khat3 == g.k3).to_numpy(dtype=float)
                rec = g.recovered.to_numpy()
                bex = np.array([ex3[b].mean() for b in boot])
                brec = np.array([rec[b].mean() for b in boot])
                summary_rows.append({"mode": mode, "run": run, "family": family, "purity": g.purity.mean(),
                                     "inverse_purity": g.inverse_purity.mean(), "recovered": rec.mean(),
                                     "recovered_lo": np.percentile(brec, 2.5), "recovered_hi": np.percentile(brec, 97.5),
                                     "recovered_1_2_pulses": g.recovered12.mean(), "recovered_3plus": g.recovered3.mean(),
                                     "exact3": ex3.mean(), "exact3_lo": np.percentile(bex, 2.5),
                                     "exact3_hi": np.percentile(bex, 97.5), "khat_reproduced": agree})  # fmt: skip
                for b, (s0, s1) in enumerate(SIZE_BINS):
                    e, r = sizes[(family, b)]
                    size_rows.append({"mode": mode, "run": run, "family": family, "pulses": _bin_name(s0, s1),
                                      "emitters": e, "recovered": r, "rate": r / e if e else np.nan})  # fmt: skip
    pd.DataFrame(summary_rows).to_csv(DEST / "detail_summary.csv", index=False)
    pd.DataFrame(size_rows).to_csv(DEST / "detail_recovery_by_size.csv", index=False)


def check(args) -> None:
    """The NumPy OPTICS ordering and scorer against scikit-learn on real windows (must agree exactly)."""

    from sklearn.cluster import OPTICS, cluster_optics_dbscan, cluster_optics_xi
    from sklearn.metrics import homogeneity_completeness_v_measure

    rng = np.random.default_rng(0)
    worst_score, worst_reach, same_order, same_labels, n = 0.0, 0.0, 0, 0, 0
    for mode in args.modes:
        labs = np.load(OUT / mode / "data" / "lab_tune.npy", mmap_mode="r")
        for run in RUNS[mode]:
            emb = np.load(OUT / mode / "runs" / run / "emb_tune.npy", mmap_mode="r")
            for i in rng.choice(len(labs), 4, replace=False):
                w, y = Window(emb[i]), np.asarray(labs[i])
                for ms in (2, 5):
                    ours = optics_ordering(w.D, ms)
                    ref = OPTICS(min_samples=ms, metric="precomputed", cluster_method="dbscan", eps=0.0).fit(w.D)
                    same_order += int((ours.ordering_ == ref.ordering_).all())
                    fin = np.isfinite(ref.reachability_)
                    worst_reach = max(
                        worst_reach, float(np.abs(ours.reachability_[fin] - ref.reachability_[fin]).max())
                    )
                    for lab_ours, lab_ref in (
                        (cluster_optics_xi(reachability=ours.reachability_, predecessor=ours.predecessor_,
                                           ordering=ours.ordering_, min_samples=ms, xi=0.05)[0],
                         cluster_optics_xi(reachability=ref.reachability_, predecessor=ref.predecessor_,
                                           ordering=ref.ordering_, min_samples=ms, xi=0.05)[0]),
                        (cluster_optics_dbscan(reachability=ours.reachability_, core_distances=ours.core_distances_,
                                               ordering=ours.ordering_, eps=0.05),
                         cluster_optics_dbscan(reachability=ref.reachability_, core_distances=ref.core_distances_,
                                               ordering=ref.ordering_, eps=0.05))):  # fmt: skip
                        same_labels += int((lab_ours == lab_ref).all())
                        worst_score = max(
                            worst_score, abs(score(y, lab_ours)[2] - homogeneity_completeness_v_measure(y, lab_ours)[2])
                        )
                    n += 1
    print(f"orderings identical {same_order}/{n}, extractions identical {same_labels}/{2 * n}, "
          f"max reachability diff {worst_reach:.2e}, max V-measure diff {worst_score:.2e}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("check", "tune", "pick", "test", "summary", "breakdown", "switch", "detail"))
    ap.add_argument("--modes", nargs="+", default=["scan", "stare"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument(
        "--extend", choices=("tune_ext", "tune_ext2"), help="tune only one extension round's configurations"
    )
    ap.add_argument("--families", nargs="+", choices=FAMILIES, help="rerun only these families (tune / test)")
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    stages = {"check": check, "tune": tune, "pick": pick, "test": test, "summary": summary, "breakdown": breakdown,
              "switch": switch, "detail": detail}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    main()
