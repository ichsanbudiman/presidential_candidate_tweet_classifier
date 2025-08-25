import argparse, json, numpy as np
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp

"""
Input JSON example:
{
  "models": ["tfidf","sbert"],
  "fold_scores": {
     "rep1_fold1": {"tfidf":0.76,"sbert":0.81},
     "rep1_fold2": {"tfidf":0.74,"sbert":0.80},
     ...
  }
}
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_json", required=True)
    args = ap.parse_args()

    with open(args.scores_json,"r") as f:
        data = json.load(f)

    models = data["models"]
    folds = sorted(data["fold_scores"].keys())

    # build score matrix: rows=folds, cols=models
    M = np.array([[data["fold_scores"][fd][m] for m in models] for fd in folds])

    # Friedman test
    stat, p = friedmanchisquare(*[M[:,j] for j in range(M.shape[1])])
    print(f"Friedman chi^2={stat:.3f}, p={p:.6f}")

    # Average ranks (1 = best)
    ranks = np.argsort(np.argsort(-M, axis=1), axis=1) + 1
    avg_ranks = ranks.mean(axis=0)
    for m, r in zip(models, avg_ranks):
        print(f"{m:15s} avg_rank={r:.3f}")

    # Nemenyi post-hoc
    pvals = sp.posthoc_nemenyi_friedman(M)
    print("\nNemenyi post-hoc p-value matrix:")
    print(pvals)

if __name__ == "__main__":
    main()

