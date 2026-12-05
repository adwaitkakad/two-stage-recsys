.PHONY: build test data train train-tt synthetic bench serve loadtest report all

build:
	g++ -O3 -march=native -shared -fPIC -std=c++17 -Wall -Wextra -o cpp/libhnsw.so cpp/hnsw.cpp

test: build
	python -m pytest -q tests

data:
	mkdir -p data
	curl -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
	cd data && unzip -o ml-1m.zip

train: build
	python -m recsys.pipeline --data data/ml-1m

# PyTorch two tower retrieval instead of ALS. Results go to artifacts_tt/
train-tt: build
	python -m recsys.pipeline --data data/ml-1m --retrieval two_tower --out artifacts_tt

synthetic: build
	python -m recsys.pipeline --synthetic

bench: build
	python scripts/bench_ann.py --n 100000 --dim 64

serve:
	uvicorn recsys.api:app --host 0.0.0.0 --port 8000

# MovieLens user ids run from 1 to 6040. For the synthetic model use: --first-user 0 --users 3000
loadtest:
	python scripts/loadtest.py --first-user 1 --users 6040 --concurrency 4 --seconds 20

report:
	python scripts/report.py artifacts RESULTS.md
	@if [ -f artifacts_tt/metrics.json ]; then python scripts/report.py artifacts_tt RESULTS_two_tower.md; fi

all: test data train train-tt bench
