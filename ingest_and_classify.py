import argparse, os, pandas as pd, joblib
from utils import clean_text
from train_classifier import embed_sbert

def load_model(bundle_path="outputs/model.joblib", backend="sbert"):
    if backend == "tfidf":
        pipe = joblib.load(bundle_path)
        return ("tfidf", pipe)
    else:
        bundle = joblib.load(bundle_path)
        return ("sbert", bundle)

def classify_texts(texts, model_tuple):
    backend, obj = model_tuple
    if backend == "tfidf":
        pipe = obj
        return pipe.predict(texts)
    else:
        bundle = obj
        emb = embed_sbert(texts, model_name=bundle["model_name"])
        emb = bundle["scaler"].transform(emb)
        return bundle["clf"].predict(emb)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tweets_csv", required=True, help="CSV with new tweets; needs text + author_id (or user_id)")
    ap.add_argument("--backend", choices=["sbert","tfidf"], default="sbert")
    ap.add_argument("--out_dir", default="outputs/new_data")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.tweets_csv, dtype=str)

    # Normalize column names
    cols = {c.lower().strip(): c for c in df.columns}
    def get_col(opts): return next((cols[o] for o in opts if o in cols), None)
    text_col = get_col(["text","tweet","content"])
    author_col = get_col(["author_id","user_id","userid","user id"])
    created_col = get_col(["created_at","date","datetime","timestamp"])
    if text_col is None or author_col is None:
        raise SystemExit(f"Missing required columns. Found: {list(df.columns)[:10]}")

    df["__text__"] = df[text_col].astype(str).map(clean_text)
    model_tuple = load_model(backend=args.backend)
    df["pred_label"] = classify_texts(df["__text__"].tolist(), model_tuple)

    # Save classified tweets
    keep = [author_col, text_col, "pred_label"]
    if created_col: keep.append(created_col)
    out_tweets = df[keep].rename(columns={author_col:"user_id"})
    tweets_path = os.path.join(args.out_dir, "classified_tweets.csv")
    out_tweets.to_csv(tweets_path, index=False)

    # Per-label user lists (BotArtist base schema)
    if created_col is not None:
        df["_created_at"] = pd.to_datetime(df[created_col], errors="coerce", utc=True)
    else:
        df["_created_at"] = pd.NaT

    for lab in sorted(out_tweets["pred_label"].unique()):
        d = df[df["pred_label"] == lab].copy()
        agg = d.groupby(df[author_col]).agg(
            created_at_min=("_created_at","min"),
            collected_at_max=("_created_at","max")
        ).reset_index().rename(columns={author_col:"user_id",
                                        "created_at_min":"created_at",
                                        "collected_at_max":"collected_at"})
        if "created_at" in agg.columns:
            agg["created_at"] = agg["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if "collected_at" in agg.columns:
            agg["collected_at"] = agg["collected_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Add canonical fields (empty/0; crawler fills later)
        for c in ["name","screen_name","description","followers_count","friends_count","listed_count","statuses_count",
                  "protected","verified","has_profile_image","has_profile_url","has_location"]:
            if c not in agg.columns:
                agg[c] = "" if c in ["name","screen_name","description"] else 0

        cols_out = ["user_id","name","screen_name","description","followers_count","friends_count","listed_count","statuses_count",
                    "created_at","collected_at","protected","verified","has_profile_image","has_profile_url","has_location"]
        agg = agg[cols_out]
        users_path = os.path.join(args.out_dir, f"users_{lab.lower()}.csv")
        agg.to_csv(users_path, index=False)

    print(f"Wrote:\n- {tweets_path}\n- users_<label>.csv per predicted class")

if __name__ == "__main__":
    main()

