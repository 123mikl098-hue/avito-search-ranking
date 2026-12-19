#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python src/prepare.py
python src/train_lgb.py
python src/train_catboost.py
python src/blend.py

test_file=data/test.csv.gz
[ -f "$test_file" ] || test_file=data/test.csv
rm -f output/submission-top10.txt
python pack_submission.py output/submission.csv --candidates "$test_file" --output output/submission-top10.txt
