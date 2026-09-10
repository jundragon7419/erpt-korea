from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# 표본 시작 (계획서 4.1)
START = "2000-01"


# ────────────────────────────────────────────────────────────
# 로더
# ────────────────────────────────────────────────────────────
def load_ecos(filename: str, name: str, daily: bool = False) -> pd.Series:
    """ECOS 내려받기 형식: '변환,원자료' 헤더 + "YYYY/MM","값"

    daily=True 이면 일별 계열을 월평균으로 집계한다(콜금리).
    """
    df = pd.read_csv(RAW / filename, encoding="utf-8-sig", dtype=str)
    df.columns = ["period", "value"]

    # 천단위 구분자 제거 후 수치화 (환율에 "1,131.07" 형태가 있음)
    val = pd.to_numeric(df["value"].str.replace(",", "", regex=False), errors="coerce")

    if daily:
        idx = pd.DatetimeIndex(pd.to_datetime(df["period"], format="%Y/%m/%d"))
        s = pd.Series(val.values, index=idx, name=name)
        s = s.groupby(idx.to_period("M")).mean()               # 월평균
    else:
        idx = pd.PeriodIndex(df["period"].str.replace("/", "-", regex=False), freq="M")
        s = pd.Series(val.values, index=idx, name=name)

    return s.sort_index()


def load_bis(filename: str, name: str) -> pd.Series:
    """BIS Data Portal 내려받기 형식: 상단 3행은 메타, 4행이 헤더"""
    df = pd.read_csv(RAW / filename, skiprows=3, encoding="utf-8-sig")

    key = df["KEY:Timeseries Key"].unique()
    assert len(key) == 1, f"NEER 파일에 계열이 여러 개 있다: {key}"
    print(f"  [NEER] 계열 확인: {key[0]}")
    assert "M.N.B" in key[0], "월별·명목·광의(M.N.B) 계열이 아니다"

    idx = pd.PeriodIndex(pd.to_datetime(df["TIME_PERIOD:Period"]), freq="M")
    s = pd.Series(df["OBS_VALUE:Value"].astype(float).values, index=idx, name=name)
    return s.sort_index()


# ────────────────────────────────────────────────────────────
# 1. 적재
# ────────────────────────────────────────────────────────────
print("=" * 64)
print("1. 원자료 적재")
print("=" * 64)

series = {
    "ER":   load_ecos("환율(ER).csv", "ER"),
    "IPI":  load_ecos("수입물가지수(IPI).csv", "IPI"),
    "PPI":  load_ecos("생산자물가지수(PPI).csv", "PPI"),
    "CPI":  load_ecos("소비자물가지수(CPI).csv", "CPI"),
    "CORE": load_ecos("근원소비자물가지수(CORE).csv", "CORE"),
    "GAP":  load_ecos("동행지수순환변동치(GAP).csv", "GAP"),
    "OIL":  load_ecos("국제유가두바이(OIL).csv", "OIL"),
    "CALL": load_ecos("콜금리(CALL).csv", "CALL", daily=True),
    "NEER": load_bis("명목실효환율(NEER).csv", "NEER"),
}

print(f"\n{'변수':<6} {'시작':<9} {'종료':<9} {'관측치':>6}")
print("-" * 34)
for k, s in series.items():
    print(f"{k:<6} {str(s.index.min()):<9} {str(s.index.max()):<9} {len(s):>6}")


# ────────────────────────────────────────────────────────────
# 2. 표본 절단 — 전 계열 공통 구간
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("2. 표본 절단")
print("=" * 64)

start = pd.Period(START, freq="M")
end = min(s.index.max() for s in series.values())
limiting = [k for k, s in series.items() if s.index.max() == end]

print(f"  시작: {start} (계획서 지정)")
print(f"  종료: {end}  ← 가장 먼저 끝나는 계열: {', '.join(limiting)}")

full = pd.period_range(start, end, freq="M")
print(f"  표본 길이: {len(full)}개월")

df = pd.DataFrame(index=full)
for k, s in series.items():
    df[k] = s.reindex(full)


# ────────────────────────────────────────────────────────────
# 3. 결측 진단 — 보간하지 않는다
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("3. 결측 진단")
print("=" * 64)

na = df.isna().sum()
if na.sum() == 0:
    print("  내부 결측 없음")
else:
    print("  ⚠ 결측 발견 — 보간하지 말고 원인을 규명할 것")
    for k, n in na[na > 0].items():
        pos = df.index[df[k].isna()]
        print(f"    {k}: {n}건 → {list(pos[:12])}{' ...' if n > 12 else ''}")
    sys.exit("결측이 있어 중단한다. 원자료를 다시 확인하라.")


# ────────────────────────────────────────────────────────────
# 4. 변수 변환
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("4. 변수 변환")
print("=" * 64)

# (a) 산출갭 영점 조정 — 순환변동치는 기준값이 100
df["gap_c"] = df["GAP"] - 100
print(f"  GAP 영점 조정: 평균 {df['GAP'].mean():.2f} → {df['gap_c'].mean():.2f}")

# (b) 로그 변환
for k in ["ER", "IPI", "PPI", "CPI", "CORE", "OIL", "NEER"]:
    df[f"ln_{k}"] = np.log(df[k])

# (c) 로그차분 = 월간 변화율
for k in ["ER", "IPI", "PPI", "CPI", "CORE", "OIL", "NEER"]:
    df[f"d_ln_{k}"] = df[f"ln_{k}"].diff()

# (d) 콜금리는 수준의 1차 차분 (이미 %단위)
df["d_CALL"] = df["CALL"].diff()

# (e) NEER 부호 확인 — 규약을 기억이 아니라 데이터로 판정
corr = df["d_ln_NEER"].corr(-df["d_ln_ER"])
print(f"\n  corr(Δln NEER, −Δln ER) = {corr:+.4f}")
if corr > 0.3:
    df["d_ln_NEER_adj"] = -df["d_ln_NEER"]
    print("  → 양(+)의 강한 상관. BIS NEER은 상승=원화 절상이므로 부호를 반전한다.")
    print("     회귀에는 d_ln_NEER_adj 를 사용할 것.")
elif corr < -0.3:
    df["d_ln_NEER_adj"] = df["d_ln_NEER"]
    print("  → 음(−)의 상관. 원/달러와 방향이 같으므로 그대로 사용한다.")
else:
    df["d_ln_NEER_adj"] = np.nan
    print("  ⚠ 상관이 약하다. 계열을 다시 확인할 것.")

# (f) 수입물가 기준통화 확인 — 원화기준이어야 한다
#     계약통화기준 지수는 환율 효과가 제거되어 있어 종속변수로 쓰면 안 된다.
c_ipi = df["d_ln_IPI"].corr(df["d_ln_ER"])
print(f"\n  corr(Δln IPI, Δln ER) = {c_ipi:+.4f}")
if c_ipi > 0.3:
    print("  → 환율과 강하게 연동. 원화기준 수입물가지수로 판단된다.")
else:
    print("  ⚠ 환율과의 연동이 약하다. 계약통화기준을 받았을 가능성이 있으니 항목명을 확인하라.")


# ────────────────────────────────────────────────────────────
# 5. 저장
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("5. 저장")
print("=" * 64)

level_cols = ["ER", "IPI", "PPI", "CPI", "CORE", "GAP", "gap_c", "OIL", "CALL", "NEER"]
diff_cols = [c for c in df.columns if c.startswith(("d_ln_", "d_CALL"))] + ["gap_c"]

df[level_cols].to_csv(OUT / "panel.csv", index_label="date")
df[diff_cols].dropna().to_csv(OUT / "panel_diff.csv", index_label="date")

print(f"  panel.csv       {df[level_cols].shape[0]}행 × {len(level_cols)}열")
print(f"  panel_diff.csv  {df[diff_cols].dropna().shape[0]}행 × {len(diff_cols)}열")
print(f"                  (차분으로 첫 달 소실)")


# ────────────────────────────────────────────────────────────
# 6. 기술통계
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("6. 기술통계 — 로그차분 기준 (단위: %)")
print("=" * 64)

stat_cols = ["d_ln_ER", "d_ln_IPI", "d_ln_PPI", "d_ln_CPI", "d_ln_CORE", "d_ln_OIL"]
desc = (df[stat_cols] * 100).describe().T[["count", "mean", "std", "min", "max"]]
print(desc.round(3).to_string())

print("\n  gap_c (수준, 단위: %p)")
print((df[["gap_c"]].describe().T[["count", "mean", "std", "min", "max"]]).round(3).to_string())
print("\n  CALL (수준, 단위: 연%)")
print((df[["CALL"]].describe().T[["count", "mean", "std", "min", "max"]]).round(3).to_string())

print("\n완료.")