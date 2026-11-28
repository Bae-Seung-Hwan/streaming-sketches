# streaming-sketches

MovieLens 1M (1,000,209 평점 이벤트) 스트림에서 **Bloom Filter · Count-Min Sketch · HyperLogLog · Reservoir Sampling** 을
직접 구현하고 정확도·메모리·처리시간 트레이드오프를 분석한 과제 코드입니다.

## 구조
```
streamlib/
  sketches.py   # 4종 알고리즘 스트리밍 구현 (해시는 mmh3 만 사용)
  vec.py        # 파라미터 스윕용 numpy 벡터화 버전 (스트리밍 구현과 비트 단위 동일 — 테스트로 검증)
  stream.py     # ratings.dat 한 줄씩 읽는 제너레이터
tests/test_equivalence.py   # 정확성(FN=0, CMS 과소추정 0, HLL merge) + 동일성 테스트
experiments/
  exp_accuracy.py  # 정확도·자료구조 크기·파라미터 스윕 → results/accuracy.json
  exp_perf.py      # 처리시간(5회 중앙값)·tracemalloc 메모리 → results/perf.json
  plots.py         # figures/*.png
```

## 실행
```bash
pip install mmh3 numpy matplotlib
mkdir -p data && cd data && curl -O https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip -j ml-1m.zip ml-1m/ratings.dat && cd ..
# sha256(ratings.dat) = 506d64ca44484487c11dc2d9a28de5c54948213e6b96285e298afe28d6ea4e0f
python tests/test_equivalence.py
python experiments/exp_accuracy.py   # 약 5분
python experiments/exp_perf.py       # 약 8분
python experiments/plots.py
```
