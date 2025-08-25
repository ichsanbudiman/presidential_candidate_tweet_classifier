import argparse, os, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_labeled_frames
from sentence_transformers import SentenceTransformer

def embed(texts, model_name="paraphrase-multilingual-mpnet-base-v2", batch_size=64):
    m = SentenceTransformer(model_name)
    X = m.encode(texts, batch_size=batch_size, show_progress_bar=True,
                 convert_to_numpy=True, normalize_embeddings=False)
    return X

def run_cv(df, backend="sbert", seed=42, repeats=10, folds=10):
    rng = np.random.RandomState(seed)
    texts = df["text"].tolist()
    y = df["label"].astype(str).values

    macro_f1s = []
    per_fold = {}
    fold_idx = 0

    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rng.randint(10**9))
        for k, (tr, te) in enumerate(skf.split(texts, y)):
            fold_idx += 1
            X_tr = [texts[i] for i in tr]; y_tr = y[tr]
            X_te = [texts[i] for i in te]; y_te = y[te]

            if backend == "tfidf":
                vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9)
                Xtr = vec.fit_transform(X_tr); Xte = vec.transform(X_te)
                clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
                clf.fit(Xtr, y_tr)
                preds = clf.predict(Xte)
            else:
                model_name = "paraphrase-multilingual-mpnet-base-v2"
                Etr = embed(X_tr, model_name=model_name); Ete = embed(X_te, model_name=model_name)
                scaler = StandardScaler(with_mean=True, with_std=True)
                Xtr = scaler.fit_transform(Etr); Xte = scaler.transform(Ete)
                clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto")
                clf.fit(Xtr, y_tr)
                preds = clf.predict(Xte)

            macro = f1_score(y_te, preds, average="macro")
            macro_f1s.append(macro)
            per_fold[f"rep{rep+1}_fold{k+1}"] = float(macro)
            print(f"[rep {rep+1}/{repeats}] fold {k+1}/{folds}: macro-F1={macro:.3f}")

    return {
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "models": [backend],
        "fold_scores": {k: {backend: v} for k, v in per_fold.items()}
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data_config.yaml")
    ap.add_argument("--backend", choices=["sbert","tfidf"], default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", default="outputs/cv_10x10.json")
    args = ap.parse_args()

    import yaml
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    df = load_labeled_frames(cfg)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    res = run_cv(df, backend=args.backend, seed=args.seed, repeats=args.repeats, folds=args.folds)
    with open(args.out, "w") as f: json.dump(res, f, indent=2)
    print("\n=== 10x10 Stratified CV Summary ===")
    print(json.dumps({k: v for k, v in res.items() if k in ["macro_f1_mean","macro_f1_std"]}, indent=2))

if __name__ == "__main__":
    main()

