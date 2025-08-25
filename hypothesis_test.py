import argparse, json, os, numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
import scikit_posthocs as sp

def load_cv_result(path, backend_key):
    with open(path, "r") as f:
        data = json.load(f)
    scores = {}
    for k, v in data["fold_scores"].items():
        scores[k] = v if isinstance(v, dict) else {backend_key: v}
    return scores

def cliffs_delta(x, y):
    x = np.array(x); y = np.array(y)
    gt = int(np.sum(x > y)); lt = int(np.sum(x < y))
    n = len(x)
    return (gt - lt) / float(n)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores_json", help="'auto' or path to JSON with cv scores")
    ap.add_argument("--out_dir", default="outputs", help="Where to write stats files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # --- Load & merge ---
    if args.scores_json == "auto":
        sbert_path = os.path.join(args.out_dir, "cv_10x10_sbert.json")
        tfidf_path = os.path.join(args.out_dir, "cv_10x10_tfidf.json")
        if not (os.path.exists(sbert_path) and os.path.exists(tfidf_path)):
            raise SystemExit("Auto mode needs outputs/cv_10x10_sbert.json and outputs/cv_10x10_tfidf.json")
        sbert_scores = load_cv_result(sbert_path, "sbert")
        tfidf_scores = load_cv_result(tfidf_path, "tfidf")
        fold_keys = sorted(set(sbert_scores) | set(tfidf_scores))
        models = ["sbert", "tfidf"]
        fold_scores = {}
        for k in fold_keys:
            fold_scores[k] = {}
            if k in sbert_scores: fold_scores[k].update(sbert_scores[k])
            if k in tfidf_scores: fold_scores[k].update(tfidf_scores[k])
        merged = {"models": models, "fold_scores": fold_scores}
    else:
        with open(args.scores_json, "r") as f:
            merged = json.load(f)

    # Save merged for transparency
    merged_path = os.path.join(args.out_dir, "cv_scores_merged.json")
    with open(merged_path, "w") as f:
        json.dump(merged, f, indent=2)

    models = list(merged["models"])
    folds = sorted(merged["fold_scores"].keys())
    M = np.array([[merged["fold_scores"][fd][m] for m in models] for fd in folds])
    k = M.shape[1]

    if k == 2:
        m1, m2 = models
        x, y = M[:, 0], M[:, 1]
        stat, p = wilcoxon(x, y, zero_method="wilcox", correction=False,
                           alternative="two-sided", mode="auto")
        cd = cliffs_delta(y, x)  # positive => m2 > m1
        out = {
            "test": "wilcoxon",
            "models": models,
            "means": {m1: float(np.mean(x)), m2: float(np.mean(y))},
            "wilcoxon": {"statistic": float(stat), "p_value": float(p)},
            "diff": {"mean_y_minus_x": float(np.mean(y - x)),
                     "median_y_minus_x": float(np.median(y - x))},
            "cliffs_delta_y_vs_x": float(cd),
        }
        out_name = f"stats_wilcoxon_{m1}_vs_{m2}.json"
        with open(os.path.join(args.out_dir, out_name), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n=== Wilcoxon signed-rank (k=2) ===\nSaved: {os.path.join(args.out_dir, out_name)}")
        print(json.dumps(out, indent=2))
        return

    if k < 2:
        raise SystemExit("Need at least 2 models to compare.")

    # k >= 3 → Friedman + Nemenyi
    stat, p = friedmanchisquare(*[M[:, j] for j in range(k)])
    ranks = np.argsort(np.argsort(-M, axis=1), axis=1) + 1
    avg_ranks = {m: float(r) for m, r in zip(models, ranks.mean(axis=0))}
    pvals = sp.posthoc_nemenyi_friedman(M)  # DataFrame

    out = {
        "test": "friedman",
        "models": models,
        "friedman": {"chi2": float(stat), "p_value": float(p)},
        "avg_ranks": avg_ranks,
        "nemenyi_pvals": pvals.values.tolist(),
        "nemenyi_index": models,
        "nemenyi_columns": models,
    }
    out_name = "stats_friedman.json"
    with open(os.path.join(args.out_dir, out_name), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== Friedman + Nemenyi (k={k}) ===\nSaved: {os.path.join(args.out_dir, out_name)}")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
