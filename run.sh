#!/bin/bash
# Helper script for running common tasks in the presidential_candidate_tweet_classifier project

set -e

echo "==== Presidential Candidate Tweet Classifier ===="

case "$1" in
  train)
    echo "[Training SBERT + LR]"
    python train_classifier.py --backend sbert --seed 42
    ;;

  train-tfidf)
    echo "[Training TF-IDF + LR]"
    python train_classifier.py --backend tfidf --seed 42
    ;;

  classify)
    if [ -z "$2" ]; then
      echo "Usage: $0 classify <path/to/new_tweets.csv>"
      exit 1
    fi
    echo "[Classifying new tweets in $2 with SBERT model]"
    python ingest_and_classify.py --tweets_csv "$2" --backend sbert
    ;;

  # ---------- Cross-Validation ----------
  cv-tfidf)
    echo "[10x10 CV: TF-IDF + LR]"
    python cv_stratified_10x10.py --backend tfidf --seed 42 --out outputs/cv_10x10_tfidf.json
    ;;

  cv-sbert-cpu)
    echo "[10x10 CV: SBERT on CPU (safe)]"
    CUDA_VISIBLE_DEVICES="" python cv_stratified_10x10.py \
      --backend sbert --device cpu --batch 16 \
      --model_name paraphrase-multilingual-mpnet-base-v2 \
      --seed 42 --out outputs/cv_10x10_sbert.json
    ;;

  cv-sbert-gpu-minilm)
    echo "[10x10 CV: SBERT on tiny GPU (MiniLM + small batch)]"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python cv_stratified_10x10.py \
      --backend sbert --device cuda --batch 8 \
      --model_name paraphrase-multilingual-MiniLM-L12-v2 \
      --seed 42 --out outputs/cv_10x10.json
    ;;

  cv-sbert-custom)
    # Usage: cv-sbert-custom <model_name> <device: cpu|cuda> <batch>
    MODEL_NAME="${2:-paraphrase-multilingual-mpnet-base-v2}"
    DEVICE="${3:-cuda}"
    BATCH="${4:-16}"
    echo "[10x10 CV: SBERT custom] model=${MODEL_NAME} device=${DEVICE} batch=${BATCH}"
    python cv_stratified_10x10.py \
      --backend sbert --device "${DEVICE}" --batch "${BATCH}" \
      --model_name "${MODEL_NAME}" \
      --seed 42 --out outputs/cv_10x10_sbert.json
    ;;

  # ---------- LOCO ----------
  loco)
    echo "[LOCO Open-set: SBERT]"
    python loco_open_set.py --backend sbert --seed 42 --out outputs/loco_open_set.json
    ;;

  loco-tfidf)
    echo "[LOCO Open-set: TF-IDF]"
    python loco_open_set.py --backend tfidf --seed 42 --out outputs/loco_open_set_tfidf.json
    ;;

  hypothesis-test)
    if [ -z "$2" ]; then
      echo "Usage: $0 hypothesis-test <auto|path/to/cv_scores.json>"
      exit 1
    fi
    echo "[Running Friedman + Nemenyi test on $2]"
    python hypothesis_test.py "$2"
    ;;
esac

