# Tweet LLM Classifier (Anies / Prabowo / Ganjar)

End-to-end toolkit to:
- Train a multilingual tweet classifier (3 classes): **ANIES**, **PRABOWO**, **GANJAR**
- Classify new tweets in batch and extract per-user lists for bot detection hydration
- Run **10×10 stratified CV**
- Run **Leave-One-Candidate-Out (LOCO)** open-set evaluation
- Compare models with **Friedman + Nemenyi** tests

## Install
```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## classifier pipeline
./run.sh train                 # trains the SBERT + Logistic Regression model (strong, modern, multilingual embeddings)
./run.sh train-tfidf           # trains a TF-IDF + Logistic Regression baseline (older baseline, cheap to train)

## output report
Models and reports are saved per backend:
SBERT → outputs/model_sbert.joblib, report_sbert.txt, metrics_sbert.json
TF-IDF → outputs/model_tfidf.joblib, report_tfidf.txt, metrics_tfidf.json

## validate model robustness
./run.sh cv                    # run 10x10 CV
./run.sh loco                  # leave-one-candidate-out test

./run.sh classify data/new.csv # classify new tweets

./run.sh friedman outputs/cv_scores.json  # Friedman test


