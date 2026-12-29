# sensor-anomaly-examples (`sensanom`)

[![test](https://github.com/fieldonelab/sensor-anomaly-examples/actions/workflows/test.yml/badge.svg)](https://github.com/fieldonelab/sensor-anomaly-examples/actions/workflows/test.yml)
[![license: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

다변량 센서 시계열(유압 시험대, 센서 17 종)에서 **부품 열화를 정상 자료만으로 찾아내는** 비지도 이상 탐지 예제입니다. 검출기 3 종을 NumPy 로 직접 구현하고(마할라노비스·PCA T²/SPE·강건 z) Isolation Forest 와 비교했습니다. **어디서 되고 어디서 안 되는지**를 숫자와 그림으로 남긴 것이 핵심입니다.

> 필드원랩이 직접 만든 **견본**입니다. 자료는 공개 자료(UCI, CC BY 4.0, ZeMA gGmbH)이며 고객 자료가 아닙니다. 출처와 라이선스: [docs/benchmark.md](docs/benchmark.md).

**3줄로 재현**

```sh
pip install -e ".[dev]"
pytest -q --cov=sensanom   # 시험 + 커버리지
python scripts/run_eval.py
```

![부품별 AUROC](figures/01_auroc_by_component.png)

## 문제와 평가 방법

- 사이클(60 초)마다 센서별 평균·표준편차·최솟값·최댓값을 뽑아 68 개 특징으로 줄입니다.
- **부품별 문제**: 「그 부품이 정상인 사이클」을 정상, 열화된 사이클을 이상으로 봅니다. 다른 부품의 상태는 마음대로 달라질 수 있어 **방해 요인**입니다(모든 부품이 정상인 사이클은 21 개뿐이라 그것만으로는 학습할 수 없습니다).
- 같은 조건의 사이클이 연달아 있어(근접 중복) 무작위로 나누면 낙관적입니다. 그래서 **조건 조합(4 부품 상태)을 묶음째로** 학습/시험에 나눕니다(20 회 반복). 시험의 정상은 학습에 없던 운전 상태입니다.
- 이상 점수의 임계값은 학습 정상의 99 % 분위수. 지표는 AUROC, 열화 단계별 검출률, 시험 정상의 오경보율입니다.

## 결과 (AUROC, 20 회 평균 ± 표준편차)

| 부품 | RobustZ | Mahalanobis | PCA T²/SPE | IsolationForest |
|---|---|---|---|---|
| 냉각기 | 0.78 ± 0.17 | 0.98 ± 0.08 | 0.97 ± 0.09 | 1.00 ± 0.01 |
| 펌프 누설 | 0.73 ± 0.07 | 0.89 ± 0.09 | 0.77 ± 0.13 | 0.61 ± 0.07 |
| 어큐뮬레이터 | 0.57 ± 0.06 | 0.76 ± 0.12 | 0.70 ± 0.10 | 0.74 ± 0.13 |
| 밸브 | 0.54 ± 0.08 | 0.50 ± 0.13 | 0.43 ± 0.08 | 0.38 ± 0.08 |

- **냉각기**는 사이클 전체의 온도가 달라져(그림 `04`) 요약 통계로 거의 완벽하게 찾습니다.
- **펌프·어큐뮬레이터**는 부분적입니다. 열화가 심할수록 잘 찾습니다(펌프 누설 2 단계의 검출률은 Mahalanobis 0.98, 1 단계 0.44).
- **밸브는 우연 수준(0.5) 이하**입니다. 밸브 지연은 사이클 약 9.4 초 부근의 **짧은 구간에서 전이 시점이 늦어지는** 현상(그림 `04` 가운데·오른쪽)이라 사이클 전체의 평균·표준편차·최솟값·최댓값에는 거의 드러나지 않습니다. 시점 정보를 담는 특징(전이 시각, 구간별 값)이 필요합니다.
- **오경보율이 높습니다**: 학습에 없던 운전 상태의 정상 사이클을 마할라노비스는 약 13~23 % 를 이상으로 판정합니다(임계값 99 % 분위수인데도). 방해 요인이 많은 설비에서는 임계값을 「정상 학습 분위수」로만 정하면 안 된다는 뜻입니다.

![단계별 검출률](figures/02_detection_by_severity.png)
![사이클 곡선](figures/04_cycle_curves.png)

## 써 보기

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                 # 13개 (저장소의 특징표로 돌아가 내려받기 불필요)
python scripts/run_eval.py                # 평가 전부 → results/eval.json, figures/01~03
python scripts/extract_features.py        # (선택) 원자료 76 MB 를 받아 특징표 다시 만들기(해시 확인)
python scripts/make_cycle_plot.py         # (선택) 사이클 곡선 그림
```

```python
from pathlib import Path
from sensanom import data
from sensanom.detectors import PCAMonitor
labels, X = data.load_csv(Path("data/hydraulic_features.csv"))
normal = X[(labels[:, 0] == 100)]               # 냉각기 정상 사이클
det = PCAMonitor().fit(normal[:300])
det.score(X[labels[:, 0] == 3]).mean() / det.score(normal[300:]).mean()   # 열화 사이클이 몇 배 높은 점수인지
```

## 시험으로 확인한 것

- AUROC 구현: 손으로 만든 경우(완전 분리·역·동점)와 무차별 대입 계산이 일치.
- 합성 자료: 마할라노비스 거리² 의 학습 평균 ≈ 차원, PCA T² 의 평균 ≈ 남긴 주성분 수, 평균 이동·부분공간 밖 잡음을 찾아냄, 상수 열이 있어도 깨지지 않음.
- 조건 묶음 분할이 학습/시험 겹침 없이 모든 정상 사이클을 포함하고 씨앗으로 재현됨.
- 특징표가 자료 설명(2,205 사이클, 냉각기 741/732/732, 완전 정상 21 개)과 맞음, 잘못된 해시의 내려받기를 거부.

## 한계

- 한 시험대·한 자료입니다. 결과는 다른 설비의 성능을 말하지 않습니다.
- **특징이 단순합니다**(사이클 요약 4 종). 밸브가 안 찾아지는 것은 방법의 한계가 아니라 특징의 한계일 수 있으며, 시점 특징을 넣어 개선했다고 주장하지 않습니다(그런 특징을 고르려면 열화 라벨을 보게 되므로 별도 검증이 필요).
- 분할 반복(20 회)의 표준편차가 큽니다(0.08~0.17). 표의 순위를 확정적으로 읽지 마세요. Isolation Forest 의 밸브 0.38 처럼 0.5 보다 작은 값은 「반대로 정상보다 덜 이상해 보인다」는 뜻이지 쓸모 있는 신호가 아닙니다.
- 사이클 단위 분류이며 연속 스트림의 실시간 이상 탐지(드리프트 대응, 지연 평가)는 다루지 않습니다.
- 임계값은 학습 정상의 99 % 분위수 하나입니다. 운영용 경보 설계가 아닙니다.

## 자료 출처 표시 (CC BY 4.0)

- 원자료: N. Helwig, E. Pignanelli, A. Schütze (ZeMA gGmbH), 「Condition monitoring of hydraulic systems」, UCI Machine Learning Repository, DOI [10.24432/C5CW21](https://doi.org/10.24432/C5CW21), 라이선스 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **변경 사항**: 원자료 전체를 이 저장소에 넣지 않았고, 필드원랩이 센서별 사이클 요약(평균·표준편차·최솟값·최댓값)을 계산한 파생 표 `data/hydraulic_features.csv` 와 그로부터 그린 그림을 제공합니다. 원저작자가 이 결과를 보증하지 않습니다.

## 라이선스

코드 [MIT](LICENSE). 그림·문서·파생 특징표는 [CC BY 4.0](LICENSE-CC-BY-4.0.md), **원자료 출처 「Helwig, Pignanelli, Schütze (ZeMA gGmbH), UCI, CC BY 4.0」** 과 「필드원랩 (Field One Lab)」을 함께 밝힙니다.
문의: contact@fieldonelab.com · https://fieldonelab.com
