#!/bin/bash
# Helper script for running common tasks in the presidential_candidate_tweet_classifier project

set -e

echo "==== Presidential Candidate Tweet Classifier ===="

case "$1" in
  train)
    echo "[Training model with SBERT backend]"
    python train_classifier.py --backend sbert --seed 42
    ;;

  train-tfidf)
    echo "[Training model with TF-IDF backend]"
    python train_classifier.py --backend tfidf --seed 42
    ;;

  classify)
    if [ -z "$2" ]; then
      echo "Usage: $0 classify <path/to/new_tweets.csv>"
      exit 1
    fi
    echo "[Classifying new tweets in $2]"
    python ingest_and_classify.py --tweets_csv "$2" --backend sbert
    ;;

  cv)
    echo "[Running 10x10 Stratified Cross Validation]"
    python cv_stratified_10x10.py --backend sbert --seed 42
    ;;

  loco)
    echo "[Running Leave-One-Candidate-Out evaluation]"
    python loco_open_set.py --backend sbert --seed 42
    ;;

  friedman)
    if [ -z "$2" ]; then
      echo "Usage: $0 friedman <outputs/cv_scores.json>"
      exit 1
    fi
    echo "[Running Friedman + Nemenyi test on $2]"
    python stats_friedman.py --scores_json "$2"
    ;;

  *)
    echo "Usage: $0 {train|train-tfidf|classify|cv|loco|friedman}"
    exit 1
    ;;
esac

