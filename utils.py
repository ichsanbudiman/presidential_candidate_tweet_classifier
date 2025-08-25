import re
import pandas as pd

def clean_text(t: str) -> str:
    if not isinstance(t, str):
        t = str(t) if t is not None else ""
    t = t.strip()
    t = re.sub(r'https?://\S+', '<URL>', t)
    t = re.sub(r'@\w+', '<USER>', t)
    t = re.sub(r'\s+', ' ', t)
    return t

def load_labeled_frames(config: dict) -> pd.DataFrame:
    frames = []
    text_col = config.get("text_column", "text")
    for spec in config["datasets"]:
        lab = spec["label"]
        path = spec["path"]
        df = pd.read_csv(path)
        if text_col not in df.columns:
            # try common fallbacks
            for alt in ["Text", "tweet_text", "Tweet", "content"]:
                if alt in df.columns:
                    df = df.rename(columns={alt: text_col})
                    break
        if text_col not in df.columns:
            raise ValueError(f"Text column '{text_col}' not found in {path}. Available: {list(df.columns)[:10]} ...")
        df[text_col] = df[text_col].astype(str).map(clean_text)
        df["label"] = lab
        frames.append(df[[text_col, "label"]].dropna())
    out = pd.concat(frames, ignore_index=True)
    out = out[out[text_col].str.len() > 0]
    return out

