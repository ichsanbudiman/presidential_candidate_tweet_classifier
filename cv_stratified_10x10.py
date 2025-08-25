# cv_stratified_10x10.py
import argparse, os, json, numpy as np, pandas as pd, gc
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_labeled_frames

# optional torch only if using sbert
def _import_sbert():
    from sentence_transformers import SentenceTransformer
    import torch
    return SentenceTransformer, torch

def embed_all(texts, model_name, device, batch_size):
    SentenceTransformer, torch = _import_sbert()
    model = SentenceTransformer(model_name, device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False
    )
    # free GPU RAM if used
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return embs

def run_cv_sbert(texts, y, model_name, device, batch, seed=42, repeats=10, folds=10):
    # 1) embed once
    E = embed_all(texts, model_name=model_name, device=device, batch_size=batch)
    # 2) CV on cached embeddings
    rng = np.random.RandomState(seed)
    macro_f1s, per_fold = [], {}
    fold_idx = 0

    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rng.randint(10**9))
        for k, (tr, te) in enumerate(skf.split(E, y)):
            fold_idx += 1
            scaler = StandardScaler(with_mean=True, with_std=True)
            Xtr = scaler.fit_transform(E[tr]); ytr = y[tr]
            Xte = scaler.transform(E[te]); yte = y[te]
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto", n_jobs=1)
            clf.fit(Xtr, ytr)
            preds = clf.predict(Xte)
            macro = f1_score(yte, preds, average="macro")
            macro_f1s.append(macro)
            per_fold[f"rep{rep+1}_fold{k+1}"] = float(macro)
            print(f"[rep {rep+1}/{repeats}] fold {k+1}/{folds}: macro-F1={macro:.3f}")

    # be tidy
    del E; gc.collect()
    return {
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "models": ["sbert"],
        "fold_scores": per_fold
    }

def run_cv_tfidf(texts, y, seed=42, repeats=10, folds=10):
    rng = np.random.RandomState(seed)
    macro_f1s, per_fold = [], {}
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rng.randint(10**9))
        for k, (tr, te) in enumerate(skf.split(texts, y)):
            X_tr = [texts[i] for i in tr]; y_tr = y[tr]
            X_te = [texts[i] for i in te]; y_te = y[te]
            vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9)
            Xtr = vec.fit_transform(X_tr); Xte = vec.transform(X_te)
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, n_jobs=1)
            clf.fit(Xtr, y_tr)
            preds = clf.predict(Xte)
            macro = f1_score(y_te, preds, average="macro")
            macro_f1s.append(macro)
            per_fold[f"rep{rep+1}_fold{k+1}"] = float(macro)
            print(f"[rep {rep+1}/{repeats}] fold {k+1}/{folds}: macro-F1={macro:.3f}")

    return {
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s)),
        "models": ["tfidf"],
        "fold_scores": per_fold
    }

def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data_config.yaml")
    ap.add_argument("--backend", choices=["sbert","tfidf"], default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", default="outputs/cv_10x10.json")
    # SBERT options
    ap.add_argument("--model_name", default="paraphrase-multilingual-mpnet-base-v2")
    ap.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    df = load_labeled_frames(cfg)
    texts = df["text"].tolist()
    y = df["label"].astype(str).values

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.backend == "tfidf":
        res = run_cv_tfidf(texts, y, seed=args.seed, repeats=args.repeats, folds=args.folds)
    else:
        # if GPU is tiny, prefer cpu or smaller model/batch
        res = run_cv_sbert(
            texts, y,
            model_name=args.model_name,
            device=args.device,
            batch=args.batch,
            seed=args.seed,
            repeats=args.repeats,
            folds=args.folds
        )

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== 10x10 Stratified CV Summary ===")
    print(json.dumps({k: v for k, v in res.items() if k in ["macro_f1_mean","macro_f1_std"]}, indent=2))

if __name__ == "__main__":
    main()
 
