# 원/달러 환율의 국내물가 전가율 추정

수입물가, 생산자물가(PPI), 소비자물가(CPI) 세 단계에서 원/달러 환율 전가율(exchange rate pass-through, ERPT)을 추정한 거시경제학원론 소논문의 코드와 자료다.

## 결과

원/달러 환율이 1% 오를 때 12개월 동안의 누적 전가율 ERPT(11)은 다음과 같다(2001년 1월부터 2025년 12월까지 월별 자료, 괄호는 95% 신뢰구간).

| 물가 | ERPT(11) |
|---|---|
| 수입물가(원화기준) | 0.627 [0.474, 0.781] |
| 생산자물가 | 0.098 [0.017, 0.179] |
| 소비자물가 | 0.067 [0.027, 0.108] |

사전에 정한 가설 판정은 다음과 같다.

- H1(최종 단계로 갈수록 전가율이 작다): 부분 성립
- H2(전가는 시차를 두고 쌓인다): CPI만 성립, 수입물가는 역전
- H3(2016년 물가목표 변경 뒤 전가율이 낮다): 수입물가만 성립

수치 출처는 `output/tables/table4_erpt.csv`와 `output/tables/table_H_verdict.csv`다. 논문 본문은 `docs/paper_draft.md`에 있다.

## 모형

로그차분 분포시차 OLS를 세 물가에 같은 형태로 적용했다.

- 설명변수: 환율 시차 0~11개월, 두바이유 시차 0~4개월, 전월 산출갭, 월 더미
- 표준오차: Newey-West HAC(lag 12)
- 누적 전가율: ERPT(h) = Σ_{i=0}^{h} β_i, 분산은 계수 공분산행렬의 선형결합으로 계산

가설과 판정 규칙은 기본 모형을 추정하기 전에 `docs/hypotheses.md`에 적고 커밋했다(커밋 599b84e).

## 자료

표본은 2000년 1월부터 2025년 12월까지 312개월이다. 원자료는 `data/raw/`에 있다.

| 변수 | 출처 | 통계표 또는 계열 |
|---|---|---|
| 원/달러 환율(월평균) | 한국은행 ECOS | 731Y006 |
| 수입물가지수(원화기준) | 한국은행 ECOS | 401Y015 |
| 수입물가지수(계약통화기준, 사후 분석용) | 한국은행 ECOS | 401Y015 |
| 생산자물가지수 | 한국은행 ECOS | 404Y014 |
| 소비자물가지수 | 한국은행 ECOS | 901Y009 |
| 근원 소비자물가지수 | 한국은행 ECOS | 901Y010 |
| 동행지수 순환변동치 | 한국은행 ECOS | 901Y067 |
| 콜금리 | 한국은행 ECOS | 721Y001 |
| 두바이유 가격 | FRED | POILDUBUSDM |
| 명목실효환율 | BIS | M.N.B.KR |

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `src/` | 분석 코드 |
| `data/raw/`, `data/processed/` | 원자료와 전처리한 패널 |
| `output/tables/`, `output/figures/` | 논문의 표와 그림을 만든 결과 파일 |
| `tests/` | 추정 함수 테스트 |
| `docs/` | 논문 초안, 가설과 판정 규칙, 연구계획서, 분석 설계서 |

## 재현

Python 3.13에서 실행했다.

```
pip install -r requirements.txt
python src/preprocess.py
python src/descriptive.py
python src/unit_root.py
python src/baseline.py
python src/structural.py
python src/posthoc.py
python -m pytest tests
```

각 스크립트가 `data/processed/`, `output/tables/`, `output/figures/`의 파일을 다시 만든다. 표와 그림이 어느 스크립트에서 나오는지는 `docs/paper_draft.md` 부록 표 C1에 정리했다.

## AI 사용

분석 코드와 논문 초안 작성에 Claude Opus 5.5(Claude Code)를 썼다. 단계별로 AI와 작성자가 맡은 일은 `docs/paper_draft.md` 부록 표 C2에 정리했다.
