"""기술통계와 시계열 도시 — 표 1, 그림 1·2 (설계서 4절 표 1, 5절 그림 1·2)

표본은 로그차분 기준 311개월(2000-02~2025-12)로 통일한다.
수준변수(gap_c, R)도 같은 구간으로 잘라 N을 맞춘다.
"""
from pathlib import Path
from typing import cast
import io
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if isinstance(sys.stdout, io.TextIOWrapper):   # cp949 콘솔에서 Δ, − 출력이 깨지지 않도록
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "output" / "tables"
FIG = ROOT / "output" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Malgun Gothic",     # Windows 기본 한글 폰트
    "axes.unicode_minus": False,        # 한글 폰트에 U+2212가 없어 −가 네모로 깨진다
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
})

INK = "#1f2a44"      # 계열 색 — 단일 계열 패널이므로 한 색으로 통일
SHADE = "#c8ced9"

# 표 1의 행 — 설계서 4절 명세 순서. (라벨, 원본 열, 배율, 단위)
# 배율 100은 로그차분을 %로 바꾸는 것. gap_c·R은 이미 %p·연% 단위다.
ROWS = [
    ("원/달러 환율 (Δln E)",    "d_ln_ER",   100.0, "%"),
    ("수입물가 (Δln P^IMP)",    "d_ln_IPI",  100.0, "%"),
    ("생산자물가 (Δln P^PPI)",  "d_ln_PPI",  100.0, "%"),
    ("소비자물가 (Δln P^CPI)",  "d_ln_CPI",  100.0, "%"),
    ("근원물가 (Δln P^CORE)",   "d_ln_CORE", 100.0, "%"),
    ("두바이유 (Δln OIL)",      "d_ln_OIL",  100.0, "%"),
    ("산출갭 (gap_c)",          "gap_c",       1.0, "%p"),
    ("콜금리 (R)",              "CALL",        1.0, "연%"),
]

# 그림 1·2의 4패널 — 설계서: 환율 / 수입물가 / PPI / CPI
PANELS = [
    ("원/달러 환율",   "ER",  "ln E",       "d_ln_ER"),
    ("수입물가지수",   "IPI", "ln P^IMP",   "d_ln_IPI"),
    ("생산자물가지수", "PPI", "ln P^PPI",   "d_ln_PPI"),
    ("소비자물가지수", "CPI", "ln P^CPI",   "d_ln_CPI"),
]

# 그림 1의 음영 구간 — 설계서 "2008-09, 2020, 2022 구간"
EVENTS = [
    ("2008-09", "2009-03", "글로벌 금융위기"),
    ("2020-02", "2020-06", "코로나19"),
    ("2022-01", "2022-12", "인플레이션"),
]


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROC / f"{name}.csv", index_col="date")
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


# ────────────────────────────────────────────────────────────
# 1. 자료 — 표본을 로그차분 기준으로 통일
# ────────────────────────────────────────────────────────────
lvl = load("panel")
dif = load("panel_diff")
SAMPLE = cast(pd.PeriodIndex, dif.index)            # 311개월

print("=" * 72)
print(f"기술통계 — 표본 {SAMPLE.min()} ~ {SAMPLE.max()}, {len(SAMPLE)}개월")
print("=" * 72)
print("  수준변수(gap_c, R)도 같은 구간으로 잘라 N을 맞춘다.")


# ────────────────────────────────────────────────────────────
# 2. 표 1 — 기술통계
# ────────────────────────────────────────────────────────────
rows = []
for label, col, scale, unit in ROWS:
    src = dif if col in dif.columns else lvl
    s = cast(pd.Series, src[col]).reindex(SAMPLE) * scale

    rows.append({
        "변수": f"{label}, {unit}",
        "N": int(s.notna().sum()),
        "평균": f"{s.mean():.3f}",
        "표준편차": f"{s.std():.3f}",
        # 설계서: 최소·최대에 발생 시점을 병기한다
        "최소": f"{s.min():.3f} ({s.idxmin()})",
        "최대": f"{s.max():.3f} ({s.idxmax()})",
    })

tab1 = pd.DataFrame(rows).set_index("변수")
tab1_note = ("주: 로그차분은 100을 곱해 %로 표시했다. 산출갭은 %p, 콜금리는 연% 수준값이며 "
             f"표본을 로그차분과 같은 {SAMPLE.min()}~{SAMPLE.max()}로 맞췄다. "
             "괄호는 최소·최대 발생 시점.")
foot = pd.DataFrame([{c: "" for c in tab1.columns}], index=pd.Index([tab1_note], name="변수"))

out1 = TAB / "table1_descriptive.csv"
pd.concat([tab1, foot]).to_csv(out1, encoding="utf-8-sig")
print("\n" + tab1.to_string())
print(f"\n  → {out1.relative_to(ROOT)}")

# 설계서 1.3의 확정값과 대조 — 어긋나면 전처리나 표본이 달라진 것이다
FIXED = {"d_ln_ER": (0.084, 2.211), "d_ln_IPI": (0.204, 2.518), "d_ln_PPI": (0.150, 0.542),
         "d_ln_CPI": (0.203, 0.359), "d_ln_CORE": (0.182, 0.231), "d_ln_OIL": (0.313, 8.930)}
bad = []
for col, (m, sd) in FIXED.items():
    s = dif[col] * 100
    if not (np.isclose(s.mean(), m, atol=5e-4) and np.isclose(s.std(), sd, atol=5e-4)):
        bad.append(f"{col}: 평균 {s.mean():.3f}/{m}, 표준편차 {s.std():.3f}/{sd}")
if bad:
    print("\n  ⚠ 설계서 1.3 확정값과 불일치 — 전처리를 확인할 것")
    for b in bad:
        print(f"    {b}")
else:
    print("  설계서 1.3 확정값과 일치(평균·표준편차 6개 계열)")


# ────────────────────────────────────────────────────────────
# 3. 그림 1 — 로그수준 4패널
# ────────────────────────────────────────────────────────────
x = SAMPLE.to_timestamp()

fig, axes = plt.subplots(4, 1, figsize=(7.5, 9), sharex=True)
for ax, (title, col, sym, _) in zip(axes, PANELS):
    y = cast(pd.Series, np.log(cast(pd.Series, lvl[col]).reindex(SAMPLE)))

    for a, b, _ in EVENTS:                     # 사건 음영을 데이터 뒤에 깐다
        ax.axvspan(cast(pd.Period, pd.Period(a, "M")).to_timestamp(),
                   cast(pd.Period, pd.Period(b, "M")).to_timestamp(),
                   color=SHADE, alpha=0.45, lw=0, zorder=0)

    ax.plot(x, y.values, color=INK, lw=1.2, zorder=3)
    ax.set_title(f"{title} ({sym}, 로그수준)", loc="left", fontsize=11, pad=6)  # 제목이 범례를 대신한다
    ax.tick_params(labelsize=9)

# 캡션은 맨 아래 패널 기준으로 붙인다(figure 좌표를 쓰면 아래 여백이 크게 남는다)
axes[-1].annotate("음영: " + ", ".join(e[2] for e in EVENTS),
                  xy=(0, -0.26), xycoords="axes fraction",
                  fontsize=8, color="#666666", va="top")
out_f1 = FIG / "fig1_log_levels.png"
fig.savefig(out_f1)
plt.close(fig)
print(f"\n  → {out_f1.relative_to(ROOT)}")


# ────────────────────────────────────────────────────────────
# 4. 그림 2 — 로그차분 4패널
# ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(7.5, 9), sharex=True)
for ax, (title, _, sym, dcol) in zip(axes, PANELS):
    y = cast(pd.Series, dif[dcol]) * 100

    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.plot(x, y.values, color=INK, lw=0.9, zorder=3)
    ax.set_title(f"{title} (Δ{sym}, 전월대비 %)", loc="left", fontsize=11, pad=6)
    ax.tick_params(labelsize=9)
    ax.margins(y=0.12)

    # 값 라벨은 각 패널의 최대 절댓값 한 점에만 붙인다(설계서: 핵심 지점에만)
    t = y.abs().idxmax()
    v = y.loc[t]
    ax.annotate(f"{v:+.2f}% ({t})",
                xy=(cast(pd.Period, pd.Period(t, "M")).to_timestamp(), v),
                xytext=(8, -1 if v > 0 else 1), textcoords="offset points",
                va="top" if v > 0 else "bottom",
                fontsize=8, color="#333333")
out_f2 = FIG / "fig2_log_diff.png"
fig.savefig(out_f2)
plt.close(fig)
print(f"  → {out_f2.relative_to(ROOT)}")
print("\n완료.")
