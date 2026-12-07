"""사후 분석(사전 등록 밖). 판정표(table_H_verdict.csv)는 바꾸지 않는다.

P1. 계약통화기준 수입물가: 기본 모형에서 종속변수만 계약통화기준 수입물가로 바꾼다.
    6.1 원인 후보 1(원화 환산)과 2(수출업자의 사후 조정)를 본다.
    원자료: ECOS 401Y015, 총지수(*AA), 계약통화기준(C), 2026-12-07 인출.
P2. H3 표본 2010-01 이후: 2008~09년 금융위기 구간을 뺀 표본으로 표 5를 다시 추정한다.

산출물:
- output/tables/tableP1_contract_currency.csv
- output/tables/tableP2_h3_post2010.csv
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import STAGES, TAB_DIR, _append_note_and_save, configure_console_utf8, fmt_est_ci  # noqa: E402
from src.model import build_design, erpt_at, fit_hac_ols, linear_combination, load_panel_diff  # noqa: E402

RAW_IPI_C = ROOT / "data" / "raw" / "수입물가지수_계약통화기준(IPI_C).csv"
BREAK_DATE = "2016-01"
P2_START = "2010-01"
HORIZONS = [0, 2, 5, 11]


def load_ipi_contract() -> pd.Series:
    """ECOS 내려받기 형식('변환,원자료' + "YYYY/MM","값")의 계약통화기준 수입물가."""
    raw = pd.read_csv(RAW_IPI_C, encoding="utf-8-sig", dtype=str)
    raw.columns = ["period", "value"]
    idx = pd.PeriodIndex(raw["period"].str.replace("/", "-", regex=False), freq="M")
    return pd.Series(pd.to_numeric(raw["value"]).to_numpy(), index=idx, name="IPI_C").sort_index()


def p1_contract_currency(df: pd.DataFrame) -> pd.DataFrame:
    ipi_c = load_ipi_contract()
    d_ln = np.log(ipi_c).diff().reindex(df.index)
    deps = {
        "원화기준 수입물가 (기본 모형)": df["d_ln_IPI"],
        "계약통화기준 수입물가": d_ln.rename("d_ln_IPI_C"),
        "차이 (원화기준 − 계약통화기준)": (df["d_ln_IPI"] - d_ln).rename("d_ln_IPI_gap"),
    }
    rows = []
    for label, y_raw in deps.items():
        y, X = build_design(df, y_raw, k=11, start_lag=0)
        res = fit_hac_ols(y, X, maxlags=12)
        b0 = linear_combination(res, {"er_L0": 1.0})
        b1 = linear_combination(res, {"er_L1": 1.0})
        s = linear_combination(res, {f"er_L{i}": 1.0 for i in range(1, 12)})
        row = {
            "종속변수": label,
            "β_0 (SE)": f"{b0.est:.3f} ({b0.se:.3f})",
            "β_1 (SE)": f"{b1.est:.3f} ({b1.se:.3f})",
            "S = Σ_{i=1}^{11} β_i (SE)": f"{s.est:.3f} ({s.se:.3f})",
            "S 양측 p": f"{s.p_two_sided:.6f}",
        }
        for h in HORIZONS:
            lc = erpt_at(res, h)
            row[f"ERPT({h}) [95% CI]"] = fmt_est_ci(lc.est, lc.ci95_low, lc.ci95_high)
        row.update({
            "N": len(y), "표본": f"{y.index.min()}~{y.index.max()}",
            "b0_est": f"{b0.est:.6f}", "b0_se": f"{b0.se:.6f}",
            "s_est": f"{s.est:.6f}", "s_se": f"{s.se:.6f}",
            "erpt11_est": f"{erpt_at(res, 11).est:.6f}", "erpt11_se": f"{erpt_at(res, 11).se:.6f}",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def p2_h3_post2010(df: pd.DataFrame) -> pd.DataFrame:
    pre_w = {f"er_L{i}": 1.0 for i in range(12)}
    diff_w = {f"D_er_L{i}": 1.0 for i in range(12)}
    start = pd.Period(P2_START, freq="M")
    rows = []
    for stage, col, kor in STAGES:
        y, X = build_design(df, col, k=11, start_lag=0, interact_from=BREAK_DATE)
        keep = X.index >= start  # 시차를 만든 뒤 표본을 자른다
        y, X = y[keep], X[keep]
        res = fit_hac_ols(y, X, maxlags=12)
        pre = linear_combination(res, pre_w)
        post = linear_combination(res, {**pre_w, **diff_w})
        dh3 = linear_combination(res, diff_w)
        n_post = int(X["D"].sum())
        rows.append({
            "물가": kor,
            "2016년 이전 ERPT(11) [95% CI]": fmt_est_ci(pre.est, pre.ci95_low, pre.ci95_high),
            "2016년 이후 ERPT(11) [95% CI]": fmt_est_ci(post.est, post.ci95_low, post.ci95_high),
            "변화분 ΔH3 [95% CI]": fmt_est_ci(dh3.est, dh3.ci95_low, dh3.ci95_high),
            "단측 p (ΔH3<0)": f"{dh3.p_less:.6f}",
            "N (이전/이후)": f"{len(y)} ({len(y) - n_post}/{n_post})",
            "pre_est": f"{pre.est:.6f}", "post_est": f"{post.est:.6f}",
            "dh3_est": f"{dh3.est:.6f}", "dh3_se": f"{dh3.se:.6f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    configure_console_utf8()
    df = load_panel_diff()

    t1 = p1_contract_currency(df)
    note1 = ("주: 사후 분석. 기본 모형(환율 0~11, 유가 0~4, gap_c_{t-1}, 월 더미, HAC lag 12)에서 종속변수만 바꿨다. "
             "계약통화기준 수입물가는 ECOS 401Y015 총지수 계약통화기준(2026-12-07 인출). "
             "'차이' 행은 원화기준과 계약통화기준 로그차분의 차이를 같은 설명변수에 회귀한 것으로, 원화 환산 부분에 해당한다.")
    out1 = TAB_DIR / "tableP1_contract_currency.csv"
    _append_note_and_save(t1, "종속변수", note1, out1)

    t2 = p2_h3_post2010(df)
    note2 = (f"주: 사후 분석. table5_structural.csv와 같은 교차항 모형(D_t = 1{{t >= {BREAK_DATE}}})을 {P2_START} 이후 표본으로 추정했다. "
             "시차는 전체 자료에서 만든 뒤 표본을 잘랐다. 2008~09년 금융위기 구간이 2016년 이전 값에 주는 영향을 보기 위한 것이다.")
    out2 = TAB_DIR / "tableP2_h3_post2010.csv"
    _append_note_and_save(t2, "물가", note2, out2)

    pd.set_option("display.width", 250)
    print(t1.iloc[:, :10].to_string(index=False))
    print()
    print(t2.iloc[:, :6].to_string(index=False))
    print(f"\n저장 완료: {out1.name}, {out2.name}")


if __name__ == "__main__":
    main()
