"""단위근·공적분 검정 — 표 2 (설계서 2.6, 4절 표 2 명세)

로그차분 OLS(설계 결정 1)의 전제인 I(1) 여부를 확인하고,
Engle-Granger로 공적분 관계를 검정한다(이기호 2012 각주 12에 대한 답).
"""
from pathlib import Path
from typing import Literal, cast
import io
import sys
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, coint
from statsmodels.tools.sm_exceptions import InterpolationWarning
import statsmodels.api as sm

if isinstance(sys.stdout, io.TextIOWrapper):   # cp949 콘솔에서 −, Δ 출력이 깨지지 않도록
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel.csv"
TAB = ROOT / "output" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

MAXLAG = 12          # 월별 자료의 관례적 상한
ALPHA = 0.05

# 코드명 → 설계서 1.1의 기호. 표 2의 행 이름은 논문 표기를 그대로 쓴다.
SYMBOL = {
    "ln_ER":   "ln E",
    "ln_IPI":  "ln P^IMP",
    "ln_PPI":  "ln P^PPI",
    "ln_CPI":  "ln P^CPI",
    "ln_CORE": "ln P^CORE",
    "ln_OIL":  "ln OIL",
    "ln_NEER": "ln NEER",
    "CALL":    "R",
    "gap_c":   "gap_c",
}
LOG_VARS = ["ER", "IPI", "PPI", "CPI", "CORE", "OIL", "NEER"]
LVL_VARS = ["CALL", "gap_c"]

# Engle-Granger 대상 — 종속 물가 3단계 + 근원
COINT_TARGETS = ["IPI", "PPI", "CPI", "CORE"]


# ────────────────────────────────────────────────────────────
# 검정 래퍼
# ────────────────────────────────────────────────────────────
def adf(s: pd.Series, regression: Literal["c", "ct"]) -> tuple[float, float, int]:
    """ADF. H0: 단위근이 있다 → p<0.05면 정상"""
    res = adfuller(s.dropna().values, maxlag=MAXLAG,
                   regression=regression, autolag="AIC", result_object=True)
    return float(res.statistic), float(res.pvalue), cast(int, res.lags)


def kpss_t(s: pd.Series, regression: Literal["c", "ct"]) -> tuple[float, float]:
    """KPSS. H0: 정상이다 → p<0.05면 단위근. ADF와 귀무가설이 반대"""
    with warnings.catch_warnings():
        # p값이 표 범위를 벗어나면 0.01/0.10으로 잘린다는 경고 — cell()에서 부등호로 표기
        warnings.simplefilter("ignore", InterpolationWarning)
        res = kpss(s.dropna().values, regression=regression, nlags="auto",
                   result_object=True)
    return float(res.statistic), float(res.pvalue)


def cell(stat: float, p: float, bounded: bool = False) -> str:
    """표 2의 셀 형식: 통계량 (p). KPSS p는 [0.01, 0.10]으로 잘려 나오므로 부등호"""
    if bounded and p <= 0.01:
        ptxt = "<0.01"
    elif bounded and p >= 0.10:
        ptxt = ">0.10"
    else:
        ptxt = f"{p:.3f}"
    return f"{stat:.3f} ({ptxt})"


def verdict(p_adf_lv: float, p_kpss_lv: float, p_adf_d: float, p_kpss_d: float) -> str:
    """설계서 2.6: 두 검정이 일치하면 확정, 엇갈리면 논문에 근거를 밝힌다"""
    if (p_adf_lv > ALPHA) and (p_kpss_lv < ALPHA) and (p_adf_d < ALPHA) and (p_kpss_d > ALPHA):
        return "I(1)"
    if (p_adf_lv < ALPHA) and (p_kpss_lv > ALPHA):
        return "I(0)"
    return "엇갈림"


# ────────────────────────────────────────────────────────────
# 1. 자료
# ────────────────────────────────────────────────────────────
df = pd.read_csv(PANEL, index_col="date")
df.index = pd.PeriodIndex(df.index, freq="M")

X = pd.DataFrame(index=df.index)
for k in LOG_VARS:
    X[f"ln_{k}"] = np.log(df[k])
for k in LVL_VARS:
    X[k] = df[k]

print("=" * 72)
print(f"단위근 검정 — 표본 {X.index.min()} ~ {X.index.max()}, {len(X)}개월")
print("=" * 72)
print(f"  ADF  H0: 단위근 있음   (p<{ALPHA} → 정상)")
print(f"  KPSS H0: 정상         (p<{ALPHA} → 단위근).  귀무가설이 서로 반대다")
print("  수준: 상수+추세(ct) / 차분: 상수(c) / ADF 시차는 AIC 자동선택")


# ────────────────────────────────────────────────────────────
# 2. 표 2 — ADF·KPSS (수준/차분)
# ────────────────────────────────────────────────────────────
rows, lags = [], []
for c, sym in SYMBOL.items():
    lv = cast(pd.Series, X[c])
    d = lv.diff()

    a_lv, pa_lv, lag_lv = adf(lv, "ct")
    k_lv, pk_lv = kpss_t(lv, "ct")
    a_d, pa_d, lag_d = adf(d, "c")
    k_d, pk_d = kpss_t(d, "c")

    rows.append({
        "변수": sym,
        "ADF (수준)":  cell(a_lv, pa_lv),
        "ADF (차분)":  cell(a_d, pa_d),
        "KPSS (수준)": cell(k_lv, pk_lv, bounded=True),
        "KPSS (차분)": cell(k_d, pk_d, bounded=True),
        "판정": verdict(pa_lv, pk_lv, pa_d, pk_d),
    })
    lags.append(f"{sym}: 수준 {lag_lv}, 차분 {lag_d}")

tab2 = pd.DataFrame(rows).set_index("변수")
print("\n" + tab2.to_string())
print("\n  [ADF 선택 시차] " + " | ".join(lags))

split = tab2.index[tab2["판정"] == "엇갈림"].tolist()
if split:
    print(f"\n  ※ ADF·KPSS가 엇갈린 변수: {', '.join(split)}")
    print("     설계서 2.6에 따라 논문에 판단 근거를 서술할 것.")


# ────────────────────────────────────────────────────────────
# 3. Engle-Granger 공적분 — ln P 를 ln E 에 회귀한 잔차의 단위근
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 72)
print("Engle-Granger 공적분 검정   H0: 공적분 없음")
print("=" * 72)
print("  1단계 ln P_t = a + b·ln E_t + u_t  →  2단계 û_t 의 ADF")
print("  (EG 임계값은 잔차가 추정된 계열임을 반영해 통상 ADF보다 엄격하다)")

crows, stats_raw = [], []
for p in COINT_TARGETS:
    y, x = X[f"ln_{p}"], X["ln_ER"]

    # 1단계 계수 b — 공적분이 성립할 때만 장기 전가율로 해석할 수 있다
    b = float(np.asarray(sm.OLS(y.values, sm.add_constant(x.values)).fit().params)[1])

    # 2단계 — coint()가 잔차 ADF + MacKinnon EG 임계값을 함께 처리한다
    stat, pval, crit = coint(y.values, x.values, trend="c",
                             maxlag=MAXLAG, autolag="AIC")
    stat, pval = float(stat), float(pval)

    stats_raw.append(stat)
    crows.append({
        "종속변수": SYMBOL[f"ln_{p}"],
        # 논문 표에 그대로 옮기므로 소수 자릿수를 고정한다(round는 -1.810을 -1.81로 만든다)
        "1단계 계수 b": f"{b:.4f}",
        "EG 통계량": f"{stat:.3f}",
        "p값": f"{pval:.4f}",
        "임계값 1%": f"{crit[0]:.3f}",
        "임계값 5%": f"{crit[1]:.3f}",
        "임계값 10%": f"{crit[2]:.3f}",
        "공적분": "있음" if pval < ALPHA else "없음",
    })

tab2b = pd.DataFrame(crows).set_index("종속변수")
print("\n" + tab2b.to_string())


# ────────────────────────────────────────────────────────────
# 4. 결론 한 줄 — 표 2 하단 각주
# ────────────────────────────────────────────────────────────
n_coint = int((tab2b["공적분"] == "있음").sum())
rng = f"{min(stats_raw):.3f}~{max(stats_raw):.3f}"

if n_coint == 0:
    note = (f"Engle–Granger 공적분 검정: {', '.join(tab2b.index)} 네 식 모두 "
            f"공적분 없음(EG 통계량 {rng}, 5% 임계값 {tab2b['임계값 5%'].iloc[0]}) "
            f"→ 오차수정항 없이 로그차분 OLS로 추정한다.")
else:
    yes = ", ".join(tab2b.index[tab2b["공적분"] == "있음"])
    note = (f"Engle–Granger 공적분 검정: {yes}에서 공적분이 확인됐다"
            f"(EG 통계량 {rng}) → 설계 결정 1과 충돌하므로 ECM 병기 여부를 재검토할 것.")

# 표 2 CSV 하단에 각주를 덧붙인다(설계서 "마지막 행 아래에 한 줄로 붙인다")
spec_note = (f"주: 괄호 안은 p값. 로그수준은 상수·추세, 로그차분은 상수를 포함했다. "
             f"ADF 시차는 AIC 자동선택(최대 {MAXLAG}), KPSS 대역폭은 자동선택. "
             f"표본 {X.index.min()}~{X.index.max()}, {len(X)}개월.")
foot = pd.DataFrame([{c: "" for c in tab2.columns} for _ in range(2)],
                    index=pd.Index([note, spec_note], name="변수"))
out2 = TAB / "table2_unit_root.csv"
pd.concat([tab2, foot]).to_csv(out2, encoding="utf-8-sig")

# 각주의 근거 숫자는 별도 파일에 남긴다(콘솔을 보고 옮기지 않기 위함)
out2b = TAB / "table2b_cointegration.csv"
tab2b.to_csv(out2b, encoding="utf-8-sig")

print("\n" + "=" * 72)
print("결론")
print("=" * 72)
print("  " + note)
if n_coint == 0:
    print('  → Campa & Goldberg(2005) 인용(NBER w8934, 9쪽): "we rejected the')
    print('     cointegration hypothesis and consequently did not apply an error')
    print('     correction model".')
print(f"\n  → {out2.relative_to(ROOT)}")
print(f"  → {out2b.relative_to(ROOT)}")
print("\n완료.")
