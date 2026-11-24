"""구조변화 검정(H3: 2016-01 더미 교차항 + HAC Wald) 및 96개월 Rolling Window 추정.

산출물:
- output/tables/table5_structural.csv    (표 5: 2016년 전후 전가율 변화와 결합 Wald)
- output/tables/table5b_rolling.csv      (96개월 rolling window ERPT(11) 및 CI 수치)
- output/tables/table_H_verdict.csv      (H3 단계별 판정 행 병합·갱신)
- output/figures/fig5_rolling_cpi.png    (그림 5 본문용: CPI rolling ERPT(11))
- output/figures/fig5_rolling_ipi.png    (그림 5 부록용: IPI rolling ERPT(11))
- output/figures/fig5_rolling_ppi.png    (그림 5 부록용: PPI rolling ERPT(11))
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import (  # noqa: E402
    FIG_DIR,
    H_STAR,
    STAGE_COLORS,
    STAGE_LABELS,
    STAGES,
    TAB_DIR,
    _append_note_and_save,
    _compute_common_ylim,
    configure_console_utf8,
    configure_matplotlib,
    fmt_est_ci,
    upsert_verdict_rows,
    verdict,
)
from src.model import (  # noqa: E402
    build_design,
    erpt_at,
    fit_hac_ols,
    linear_combination,
    load_panel_diff,
    wald_joint_zero,
)

BREAK_DATE = "2016-01"
ROLLING_WINDOW = 96


def compute_rolling_erpt(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """전체 표본 설계행렬(T=300)에서 96개월 창(205개)을 슬라이딩하여 ERPT(11)을 추정한다."""
    designs: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
    for stage, col, _ in STAGES:
        designs[stage] = build_design(df, col, k=11, start_lag=0)

    idx_full = designs["IPI"][1].index
    n_total = len(idx_full)
    n_windows = n_total - window + 1
    if n_windows <= 0:
        raise ValueError(f"표본 길이({n_total})가 rolling 창 길이({window})보다 짧습니다.")

    rows: list[dict[str, str | float]] = []
    for start_i in range(n_windows):
        end_i = start_i + window
        w_start = str(idx_full[start_i])
        w_end = str(idx_full[end_i - 1])
        row: dict[str, str | float] = {
            "window_start": w_start,
            "window_end": w_end,
        }
        for stage, _, _ in STAGES:
            y_all, X_all = designs[stage]
            y_win = y_all.iloc[start_i:end_i]
            X_win = X_all.iloc[start_i:end_i]
            res_win = fit_hac_ols(y_win, X_win, maxlags=12)
            lc = erpt_at(res_win, H_STAR)
            row[f"{stage}_est"] = float(lc.est)
            row[f"{stage}_se"] = float(lc.se)
            row[f"{stage}_ci95_low"] = float(lc.ci95_low)
            row[f"{stage}_ci95_high"] = float(lc.ci95_high)
            row[f"{stage}_ci90_low"] = float(lc.ci90_low)
            row[f"{stage}_ci90_high"] = float(lc.ci90_high)
        rows.append(row)

    return pd.DataFrame(rows)


def plot_rolling_stage(
    roll_df: pd.DataFrame,
    stage: str,
    ylim: tuple[float, float],
    out_path: Path,
    *,
    is_main_text: bool,
) -> None:
    """단일 물가 단계의 96개월 rolling ERPT(11) 경로와 95% CI를 공통 y축으로 도시한다."""
    configure_matplotlib()
    x_dates = pd.PeriodIndex(roll_df["window_end"], freq="M").to_timestamp()
    est = roll_df[f"{stage}_est"].to_numpy(dtype=float)
    lo = roll_df[f"{stage}_ci95_low"].to_numpy(dtype=float)
    hi = roll_df[f"{stage}_ci95_high"].to_numpy(dtype=float)
    color = STAGE_COLORS[stage]

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.axhline(0.0, color="#666666", lw=0.9, ls="-", zorder=1)

    break_ts = pd.Period(BREAK_DATE, freq="M").to_timestamp()
    ax.axvline(break_ts, color="#444444", lw=1.0, ls="--", zorder=2)
    y_annot = ylim[1] - 0.06 * (ylim[1] - ylim[0])
    ax.annotate(
        "물가안정목표 2% 단일화 (2016-01)",
        xy=(break_ts, y_annot),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        color="#333333",
        va="top",
        ha="left",
    )

    ax.fill_between(x_dates, lo, hi, color=color, alpha=0.18, lw=0, zorder=2)
    ax.plot(x_dates, est, color=color, lw=1.8, zorder=3)

    # 선 끝에 직접 라벨 부착 (범례 박스 미사용)
    last_x = x_dates[-1]
    last_y = float(est[-1])
    ax.annotate(
        f"{STAGE_LABELS[stage]}\n{last_y:.3f}",
        xy=(last_x, last_y),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=color,
        va="center",
        ha="left",
        annotation_clip=False,
    )

    role_tag = "본문 그림 5" if is_main_text else "부록"
    ax.set_ylim(*ylim)
    ax.set_xlim(x_dates[0], x_dates[-1] + pd.DateOffset(months=22))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("96개월 창의 종료 시점 (2008-12 ~ 2025-12)", fontsize=10)
    ax.set_ylabel("12개월 누적 전가율 ERPT(11)", fontsize=10)
    ax.set_title(
        f"{STAGE_LABELS[stage]} 96개월 Rolling ERPT(11) 경로 ({role_tag}, 95% CI)",
        loc="left",
        fontsize=11,
        pad=8,
    )
    ax.tick_params(labelsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    configure_console_utf8()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_panel_diff()

    # ────────────────────────────────────────────────────────────
    # 1. H3 구조변화 더미 교차항 모형 (D_t = 1{t >= 2016-01}, 월 더미 비교차)
    # ────────────────────────────────────────────────────────────
    pre_weights = {f"er_L{i}": 1.0 for i in range(12)}
    diff_weights = {f"D_er_L{i}": 1.0 for i in range(12)}
    post_weights = {**pre_weights, **diff_weights}
    d_er_names = [f"D_er_L{i}" for i in range(12)]

    t5_rows: list[dict[str, str]] = []
    h3_verdict_rows: list[dict[str, str]] = []
    sample_str = ""
    n_obs = 0
    n_pre = 0
    n_post = 0

    for stage, col, kor_label in STAGES:
        y, X = build_design(df, col, k=11, start_lag=0, interact_from=BREAK_DATE)
        sample_str = f"{X.index.min()}~{X.index.max()}"
        n_obs = len(X)
        n_post = int(X["D"].sum())
        n_pre = n_obs - n_post

        res = fit_hac_ols(y, X, maxlags=12)
        lc_pre = linear_combination(res, pre_weights)
        lc_post = linear_combination(res, post_weights)
        lc_dh3 = linear_combination(res, diff_weights)
        wald_stat, wald_p, wald_df = wald_joint_zero(res, d_er_names)

        v_h3 = verdict("H3", stage, [lc_dh3])

        t5_rows.append(
            {
                "물가": kor_label,
                "2016년 이전 ERPT(11) [95% CI]": fmt_est_ci(lc_pre.est, lc_pre.ci95_low, lc_pre.ci95_high, digits=3),
                "2016년 이후 ERPT(11) [95% CI]": fmt_est_ci(lc_post.est, lc_post.ci95_low, lc_post.ci95_high, digits=3),
                "변화분 ΔH3 [95% CI]": fmt_est_ci(lc_dh3.est, lc_dh3.ci95_low, lc_dh3.ci95_high, digits=3),
                "변화분 ΔH3 [90% CI]": fmt_est_ci(lc_dh3.est, lc_dh3.ci90_low, lc_dh3.ci90_high, digits=3),
                "단측 p (H3: ΔH3<0)": f"{lc_dh3.p_less:.6f}",
                f"결합 HAC Wald χ²({wald_df}) (p)": f"{wald_stat:.3f} ({wald_p:.4f})",
                "H3 판정": v_h3,
                "pre_est": f"{lc_pre.est:.6f}",
                "pre_se": f"{lc_pre.se:.6f}",
                "post_est": f"{lc_post.est:.6f}",
                "post_se": f"{lc_post.se:.6f}",
                "dh3_est": f"{lc_dh3.est:.6f}",
                "dh3_se": f"{lc_dh3.se:.6f}",
                "wald_chi2": f"{wald_stat:.6f}",
                "wald_p": f"{wald_p:.6f}",
            }
        )

        h3_verdict_rows.append(
            {
                "가설": "H3",
                "단계": stage,
                "통계량": "ΔH3 = Σ_{i=0}^{11} β_i^D",
                "값": f"{lc_dh3.est:.6f}",
                "SE": f"{lc_dh3.se:.6f}",
                "단측 p": f"{lc_dh3.p_less:.6f}",
                "규칙 문자열": "ΔH3<0 단측 p<0.05 성립; ΔH3>0 유의 역전; 그 외 불성립",
                "판정": v_h3,
            }
        )

    note_t5 = (
        f"주: D_t = 1{{t >= {BREAK_DATE}}}. 월 더미 11개를 제외한 모든 설명변수(상수, 환율 시차 0~11, 유가 시차 0~4, gap_c_{{t-1}})에 "
        f"D_t 교차항을 포함해 추정했다(표본 {sample_str}, 총 N={n_obs}: 2016년 이전 {n_pre}개월, 이후 {n_post}개월). "
        f"표준오차와 결합 Wald 검정은 Newey-West HAC(lag 12) 기준이며 판정은 ΔH3 < 0 단측 5%(환율 외생성 가정하)."
    )
    out_t5 = TAB_DIR / "table5_structural.csv"
    _append_note_and_save(pd.DataFrame(t5_rows), "물가", note_t5, out_t5)

    out_verdict = TAB_DIR / "table_H_verdict.csv"
    verdict_df = upsert_verdict_rows(h3_verdict_rows, out_verdict)

    # ────────────────────────────────────────────────────────────
    # 2. 96개월 Rolling Window 추정 및 그림 5 (3개 파일, 공통 y축)
    # ────────────────────────────────────────────────────────────
    roll_df = compute_rolling_erpt(df, window=ROLLING_WINDOW)
    assert len(roll_df) == 205
    assert roll_df["window_end"].iloc[0] == "2008-12"
    assert roll_df["window_end"].iloc[-1] == "2025-12"

    roll_fmt = roll_df.copy()
    for col in roll_fmt.columns:
        if col not in ("window_start", "window_end"):
            roll_fmt[col] = roll_fmt[col].map(lambda v: f"{float(v):.6f}")
    out_t5b = TAB_DIR / "table5b_rolling.csv"
    roll_fmt.to_csv(out_t5b, index=False, encoding="utf-8")

    all_roll_vals = np.concatenate(
        [
            np.concatenate(
                [
                    roll_df[f"{st}_ci95_low"].to_numpy(dtype=float),
                    roll_df[f"{st}_ci95_high"].to_numpy(dtype=float),
                    roll_df[f"{st}_est"].to_numpy(dtype=float),
                ]
            )
            for st, _, _ in STAGES
        ]
        + [np.array([0.0])]
    )
    common_roll_ylim = _compute_common_ylim(all_roll_vals, pad_frac=0.06)

    fig_paths = {
        "CPI": (FIG_DIR / "fig5_rolling_cpi.png", True),
        "IPI": (FIG_DIR / "fig5_rolling_ipi.png", False),
        "PPI": (FIG_DIR / "fig5_rolling_ppi.png", False),
    }
    for stage, (fpath, is_main) in fig_paths.items():
        plot_rolling_stage(roll_df, stage, common_roll_ylim, fpath, is_main_text=is_main)

    print("=" * 76)
    print(f"구조변화(H3, 기점 {BREAK_DATE}) 및 {ROLLING_WINDOW}개월 Rolling 추정 완료 (창 {len(roll_df)}개)")
    print("=" * 76)
    for r in t5_rows:
        print(
            f"  {r['물가']:<12} 이전={r['2016년 이전 ERPT(11) [95% CI]']} | "
            f"이후={r['2016년 이후 ERPT(11) [95% CI]']} | "
            f"ΔH3={r['변화분 ΔH3 [95% CI]']} (단측 p={r['단측 p (H3: ΔH3<0)']}) | "
            f"Wald={r['결합 HAC Wald χ²(12) (p)']} -> {r['H3 판정']}"
        )
    print("\n[전체 가설 판정표 (H1, H2, H3)]")
    print(verdict_df.to_string(index=False))
    print(f"\n[그림 5 공통 y축 범위] [{common_roll_ylim[0]:.4f}, {common_roll_ylim[1]:.4f}]")
    print(
        f"저장 완료: {out_t5.name}, {out_t5b.name}, {out_verdict.name}, "
        + ", ".join(p.name for p, _ in fig_paths.values())
    )


if __name__ == "__main__":
    main()
