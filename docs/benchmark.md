# 벤치마킹과 자료 출처 (2026-12-29)

## 자료

**Condition monitoring of hydraulic systems** — N. Helwig, E. Pignanelli, A. Schütze (ZeMA gGmbH, Saarbrücken). UCI Machine Learning Repository, DOI 10.24432/C5CW21. **라이선스 CC BY 4.0**(UCI 자료 페이지와 자료의 `documentation.txt` 에서 확인). 유압 시험대에서 60 초 부하 사이클 2,205 회를 센서 17 종으로 측정했고, 냉각기·밸브·펌프·어큐뮬레이터 네 부품의 상태를 단계적으로 바꿨다.
관련 논문: Helwig, Pignanelli, Schütze, 「Condition monitoring of a complex hydraulic system using multivariate statistics」, IEEE I2MTC 2015 (제목·학회는 자료 설명 문서에서 확인한 것이며 원문은 읽지 못했다).

- 원자료(76 MB, zip sha256 `24128aad…79af1f2`)는 저장소에 넣지 않고 내려받는다(`scripts/extract_features.py`가 해시를 확인).
- 저장소의 `data/hydraulic_features.csv` 는 위 자료에서 **내가 계산한 파생 표**(센서별 평균·표준편차·최솟값·최댓값, 68 열)이며 같은 CC BY 4.0 조건으로 출처를 밝혀 제공한다. 그림 중 사이클 곡선(`04_cycle_curves.png`)도 같은 자료에서 그렸다.

## 도구와 비교한 것

| 대상 | 라이선스(2026-12-29 GitHub API) | 관계 |
|---|---|---|
| scikit-learn (`scikit-learn/scikit-learn`) | BSD-3-Clause | **IsolationForest 기준선에만** 사용(개발 의존). 나머지 검출기는 NumPy 로 직접 작성 |
| Numenta NAB (`numenta/NAB`) | MIT(API 표시) | 시계열 이상 탐지 벤치마크. 이 예제는 쓰지 않음 |
| SKAB (`waico/SKAB`) | GPL-3.0 | 비슷한 시험대 자료이지만 **자료가 GPL-3.0 이라 쓰지 않음**(그림·표를 CC BY 4.0 으로 내기 어려움) |

## 방법의 출처

- Hotelling T² 와 SPE(Q) 잔차: 다변량 통계적 공정 감시의 표준 지표(예: Jackson & Mudholkar, Technometrics 21, 1979; Kourti & MacGregor, Chemom. Intell. Lab. Syst. 28, 1995). 한계값은 문헌의 분포 근사식 대신 **정상 학습 자료의 99 % 분위수**를 썼다.
- 마할라노비스 거리 + 수축 공분산(Ledoit–Wolf 계열 아이디어를 단순화한 고정 수축 계수 0.01).
- Isolation Forest: Liu, Ting, Zhou, ICDM 2008.

> 인용의 쪽·권호는 확인하지 못했다.
