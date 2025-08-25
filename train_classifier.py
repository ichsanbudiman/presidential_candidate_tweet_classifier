import argparse, os, json, joblib, numpy as np, pandas as pd, yaml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_labeled_frames
from sentence_transformers import SentenceTransformer

def embed_sbert(texts, model_name="paraphrase-multilingual-mpnet-base-v2", batch_size=64):
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=False)
    return embs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="data_config.yaml")
    ap.add_argument("--backend", choices=["sbert","tfidf"], default="sbert")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict", type=str, default=None,
                    help="Predict a single string (requires trained model)")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    text_col = cfg.get("text_column", "text")
    df = load_labeled_frames(cfg)

    # backend-specific paths
    os.makedirs("outputs", exist_ok=True)
    model_path   = f"outputs/model_{args.backend}.joblib"
    report_path  = f"outputs/report_{args.backend}.txt"
    metrics_path = f"outputs/metrics_{args.backend}.json"

    # Single prediction mode
    if args.predict is not None:
        if not os.path.exists(model_path):
            raise SystemExit(f"Model not found at {model_path}. Train with this backend first.")
        if args.backend == "tfidf":
            pipe = joblib.load(model_path)
            print(pipe.predict([args.predict.strip()])[0])
            return
        else:
            bundle = joblib.load(model_path)
            emb = embed_sbert([args.predict.strip()], model_name=bundle["model_name"])
            emb = bundle["scaler"].transform(emb)
            print(bundle["clf"].predict(emb)[0])
            return

    X = df[text_col].tolist()
    y = df["label"].tolist()

    # Split: train/val/test
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y,
        test_size=cfg.get("test_size",0.15)+cfg.get("val_size",0.15),
        stratify=y, random_state=args.seed
    )
    rel_val = cfg.get("val_size",0.15) / (cfg.get("test_size",0.15)+cfg.get("val_size",0.15))
    from sklearn.model_selection import train_test_split as split2
    X_val, X_test, y_val, y_test = split2(X_tmp, y_tmp, test_size=1.0-rel_val, stratify=y_tmp, random_state=args.seed)

    if args.backend == "tfidf":
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=0.9)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        txt = classification_report(y_test, pred, digits=3, output_dict=False)
        with open(report_path, "w") as f: f.write(txt)
        from sklearn.metrics import classification_report as cr
        js = cr(y_test, pred, digits=3, output_dict=True)
        with open(metrics_path, "w") as f: json.dump(js, f, indent=2)
        joblib.dump(pipe, model_path)
        print(f"[saved] {model_path}\n[saved] {report_path}\n[saved] {metrics_path}")
        print(txt)
        return

    # SBERT backend
    model_name = "paraphrase-multilingual-mpnet-base-v2"
    E_train = embed_sbert(X_train, model_name=model_name)
    E_val   = embed_sbert(X_val,   model_name=model_name)
    E_test  = embed_sbert(X_test,  model_name=model_name)

    scaler = StandardScaler(with_mean=True, with_std=True)
    E_train_s = scaler.fit_transform(E_train)
    E_val_s   = scaler.transform(E_val)
    E_test_s  = scaler.transform(E_test)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, multi_class="auto")
    clf.fit(E_train_s, y_train)

    pred = clf.predict(E_test_s)
    txt = classification_report(y_test, pred, digits=3, output_dict=False)
    with open(report_path, "w") as f: f.write(txt)

    from sklearn.metrics import classification_report as cr
    js = cr(y_test, pred, digits=3, output_dict=True)
    with open(metrics_path, "w") as f: json.dump(js, f, indent=2)

    bundle = {"model_name": model_name, "scaler": scaler, "clf": clf}
    joblib.dump(bundle, model_path)
    print(f"[saved] {model_path}\n[saved] {report_path}\n[saved] {metrics_path}")
    print(txt)

if __name__ == "__main__":
    main()

