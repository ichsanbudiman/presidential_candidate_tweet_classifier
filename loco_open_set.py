import argparse, os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_labeled_frames
from sentence_transformers import SentenceTransformer

CANDS = ["ANIES","PRABOWO","GANJAR"]

def embed(texts, model_name="paraphrase-multilingual-mpnet-base-v2", batch_size=64):
    m = SentenceTransformer(model_name)
    return m.encode(texts, batch_size=batch_size, show_progress_bar=True,
                    convert_to_numpy=True, normalize_embeddings=False)

def best_tau_from_pr(y_true, y_scores):
    p, r, thr = precision_recall_curve(y_true, y_scores)
    f1 = (2*p*r)/(p+r+1e-12)
    idx = np.nanargmax(f1)
    tau = thr[idx] if idx < len(thr) else 1.0
    return float(tau), float(f1[idx])

def run_loco(df, backend="sbert", seed=42):
    results = {}
    for held in CANDS:
        train_df = df[df["label"] != held].copy()
        test_df  = df[df["label"] == held].copy()

        tr_df, va_df = train_test_split(train_df, test_size=0.15, stratify=train_df["label"], random_state=seed)

        Xtr, ytr = tr_df["text"].tolist(), tr_df["label"].tolist()
        Xva, yva = va_df["text"].tolist(), va_df["label"].tolist()
        Xte, yte = test_df["text"].tolist(), test_df["label"].tolist()

        if backend == "tfidf":
            vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9)
            Xtr_mat = vec.fit_transform(Xtr); Xva_mat = vec.transform(Xva); Xte_mat = vec.transform(Xte)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto")
            clf.fit(Xtr_mat, ytr)
            proba_va = clf.predict_proba(Xva_mat); proba_te = clf.predict_proba(Xte_mat)
        else:
            model_name = "paraphrase-multilingual-mpnet-base-v2"
            Etr = embed(Xtr, model_name=model_name); Eva = embed(Xva, model_name=model_name); Ete = embed(Xte, model_name=model_name)
            scaler = StandardScaler(with_mean=True, with_std=True)
            Xtr_s = scaler.fit_transform(Etr); Xva_s = scaler.transform(Eva); Xte_s = scaler.transform(Ete)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto")
            clf.fit(Xtr_s, ytr)
            proba_va = clf.predict_proba(Xva_s); proba_te = clf.predict_proba(Xte_s)

        # Tune tau using known-class validation (max probability as "knownness")
        y_known = np.ones(len(Xva))
        maxp_va = proba_va.max(axis=1)
        tau, f1_est = best_tau_from_pr(y_known, maxp_va)

        # Apply to held-out (all unknown)
        maxp_te = proba_te.max(axis=1)
        pred_known = (maxp_te >= tau).astype(int)
        y_true_unknown = np.ones_like(pred_known)  # all test are unseen candidate
        p, r, f1, _ = precision_recall_fscore_support(y_true_unknown, 1 - pred_known, average="binary", zero_division=0)

        results[held] = {
            "tau": tau,
            "val_known_f1_at_tau": f1_est,
            "unknown_precision": float(p),
            "unknown_recall": float(r),
            "unknown_f1": float(f1),
            "n_test": int(len(y_true_unknown))
        }
        print(f"[LOCO] Held-out {held}: UNKNOWN F1={f1:.3f} (tau={tau:.3f}, n_test={len(y_true_unknown)})")

    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data_config.yaml")
    ap.add_argument("--backend", choices=["sbert","tfidf"], default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/loco_open_set.json")
    args = ap.parse_args()

    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    df = load_labeled_frames(cfg)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res = run_loco(df, backend=args.backend, seed=args.seed)
    with open(args.out, "w") as f: json.dump(res, f, indent=2)
    print("\n=== LOCO Summary ===")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()

