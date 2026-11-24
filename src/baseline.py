"""기본 모형 추정, 가설 H1·H2 판정, 탐색 분석(E1), 선행연구 비교 및 강건성 분석.

산출물:
- output/tables/table3_baseline.csv     (표 3: 기본 모형 회귀 결과)
- output/tables/table4_erpt.csv         (표 4: 시차별 누적 전가율, 95%·90% CI)
- output/tables/table4b_diff.csv        (표 4b: 단계 간 차분 회귀, H1)
- output/tables/table_H_verdict.csv     (가설 판정표: H1, H2 기록; H3는 structural.py에서 병합)
- output/tables/table6_core.csv         (표 6: 총지수 vs 근원 CPI, E1 탐색 분석)
- output/tables/table7_comparison.csv   (표 7: 국내외 선행연구 비교)
- output/tables/tableA2_robustness.csv  (부록 표 A2: 강건성 종합 6개 변형)
- output/figures/fig3_erpt.png          (그림 3: 단계별 누적 전가율 곡선과 95% CI)
"""
from __future__ import annotations

import io
from pathlib import Path
import sys
from typing import Literal, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
    LinearCombResult,
    ar_cumulative_irf,
    build_design,
    compute_er_vif,
    erpt_at,
    erpt_curve,
    fit_hac_ols,
    linear_combination,
    load_panel_diff,
)

TAB_DIR = ROOT / "output" / "tables"
FIG_DIR = ROOT / "output" / "figures"

ALPHA = 0.05
H_STAR = 11
TABLE4_HORIZONS = [0, 2, 3, 5, 6, 8, 11]
TABLE6_HORIZONS = [3, 6, 11]

STAGES: list[tuple[str, str, str]] = [
    ("IPI", "d_ln_IPI", "수입물가(IPI)"),
    ("PPI", "d_ln_PPI", "생산자물가(PPI)"),
    ("CPI", "d_ln_CPI", "소비자물가(CPI)"),
]

STAGE_COLORS: dict[str, str] = {
    "IPI": "#1b4f72",
    "PPI": "#b9770e",
    "CPI": "#922b21",
}

STAGE_LABELS: dict[str, str] = {
    "IPI": "수입물가 (IPI)",
    "PPI": "생산자물가 (PPI)",
    "CPI": "소비자물가 (CPI)",
}

VERDICT_COLUMNS = [
    "가설",
    "단계",
    "통계량",
    "값",
    "SE",
    "단측 p",
    "규칙 문자열",
    "판정",
]

VerdictCategory = Literal["성립", "부분 성립", "역전", "불성립"]


def configure_console_utf8() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Malgun Gothic",
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#888888",
        }
    )


def sig_stars(p_two_sided: float) -> str:
    if p_two_sided < 0.01:
        return "***"
    if p_two_sided < 0.05:
        return "**"
    if p_two_sided < 0.10:
        return "*"
    return ""


def fmt_est_ci(est: float, low: float, high: float, digits: int = 3) -> str:
    return f"{est:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def fmt_coef_se(est: float, se: float, p_two_sided: float, digits: int = 4) -> str:
    return f"{est:.{digits}f}{sig_stars(p_two_sided)} ({se:.{digits}f})"


def verdict(
    hypothesis: Literal["H1", "H2", "H3"],
    stage: str,
    stats: Sequence[LinearCombResult] | LinearCombResult,
    *,
    alpha: float = ALPHA,
) -> VerdictCategory:
    """docs/hypotheses.md 사전 등록 규칙에 따라 단측 5% 가설 판정을 반환한다.

    반환 범주: '성립' / '부분 성립' / '역전' / '불성립'
    """
    stat_list = [stats] if isinstance(stats, LinearCombResult) else list(stats)

    if hypothesis == "H1":
        if len(stat_list) != 2:
            raise ValueError("H1 판정에는 (Δ1, Δ2) 두 통계량이 필요합니다.")
        d1, d2 = stat_list
        if d1.p_less < alpha or d2.p_less < alpha:
            return "역전"
        sig1 = d1.p_greater < alpha
        sig2 = d2.p_greater < alpha
        if sig1 and sig2:
            return "성립"
        if sig1 or sig2:
            return "부분 성립"
        return "불성립"

    if hypothesis == "H2":
        if stage == "IPI":
            if len(stat_list) != 2:
                raise ValueError("H2 IPI 판정에는 (S, 1-β0) 두 통계량이 필요합니다.")
            s_stat, one_minus_b0 = stat_list
            if s_stat.p_less < alpha:
                return "역전"
            sig_s = s_stat.p_greater < alpha
            sig_b0 = one_minus_b0.p_greater < alpha
            if sig_s and sig_b0:
                return "성립"
            if sig_s or sig_b0:
                return "부분 성립"
            return "불성립"
        if stage in ("PPI", "CPI"):
            if len(stat_list) != 1:
                raise ValueError(f"H2 {stage} 판정에는 S 통계량 1개가 필요합니다.")
            s_stat = stat_list[0]
            if s_stat.p_less < alpha:
                return "역전"
            if s_stat.p_greater < alpha:
                return "성립"
            return "불성립"
        raise ValueError(f"지원하지 않는 H2 단계입니다: {stage}")

    if hypothesis == "H3":
        if stage not in ("IPI", "PPI", "CPI"):
            raise ValueError(f"지원하지 않는 H3 단계입니다: {stage}")
        if len(stat_list) != 1:
            raise ValueError("H3 단계별 판정에는 ΔH3 통계량 1개가 필요합니다.")
        dh3 = stat_list[0]
        if dh3.p_less < alpha:
            return "성립"
        if dh3.p_greater < alpha:
            return "역전"
        return "불성립"

    raise ValueError(f"지원하지 않는 가설 이름입니다: {hypothesis}")


def upsert_verdict_rows(new_rows: list[dict[str, str]], out_path: Path) -> pd.DataFrame:
    """table_H_verdict.csv에서 교체 대상 가설 행을 갱신하고 H1 -> H2 -> H3 순으로 저장한다."""
    new_df = pd.DataFrame(new_rows, columns=VERDICT_COLUMNS)
    replaced_hyps = set(new_df["가설"].unique())

    if out_path.exists():
        existing = pd.read_csv(out_path, encoding="utf-8-sig", dtype=str)
        if list(existing.columns) == VERDICT_COLUMNS:
            kept = existing[~existing["가설"].isin(replaced_hyps)]
            merged = pd.concat([kept, new_df], ignore_index=True)
        else:
            merged = new_df
    else:
        merged = new_df

    hyp_order = {"H1": 0, "H2": 1, "H3": 2}
    merged["__ord__"] = merged["가설"].map(lambda h: hyp_order.get(h, 99))
    merged = merged.sort_values("__ord__", kind="mergesort").drop(columns=["__ord__"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False, encoding="utf-8")
    return merged


def _append_note_and_save(df: pd.DataFrame, index_col: str, note: str, path: Path) -> None:
    tab = df.set_index(index_col)
    foot = pd.DataFrame([{c: "" for c in tab.columns}], index=pd.Index([note], name=index_col))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([tab, foot]).to_csv(path, encoding="utf-8")


def _compute_common_ylim(values: np.ndarray, pad_frac: float = 0.06) -> tuple[float, float]:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    vmin = min(vmin, 0.0)
    vmax = max(vmax, 0.0)
    span = vmax - vmin if vmax > vmin else 1.0
    pad = span * pad_frac
    return vmin - pad, vmax + pad


def _resolve_end_label_positions(y_targets: dict[str, float], min_gap: float) -> dict[str, float]:
    """선 끝 직접 라벨이 서로 겹치지 않도록 최소 수직 간격을 확보한다."""
    ordered = sorted(y_targets.items(), key=lambda kv: kv[1])
    placed: list[tuple[str, float]] = []
    for key, y_val in ordered:
        if not placed:
            placed.append((key, y_val))
        else:
            prev_key, prev_y = placed[-1]
            if y_val - prev_y < min_gap:
                # 두 라벨을 대칭적으로 조금씩 벌린다
                mid = 0.5 * (prev_y + y_val)
                placed[-1] = (prev_key, mid - 0.5 * min_gap)
                placed.append((key, mid + 0.5 * min_gap))
            else:
                placed.append((key, y_val))
    return dict(placed)


def plot_fig3(curves: dict[str, pd.DataFrame], out_path: Path) -> tuple[float, float]:
    """그림 3: 세 단계 누적 전가율 곡선과 95% CI 음영, 직접 라벨."""
    configure_matplotlib()
    all_vals = np.concatenate(
        [
            np.concatenate([c["ci95_low"].to_numpy(), c["ci95_high"].to_numpy(), c["est"].to_numpy()])
            for c in curves.values()
        ]
        + [np.array([0.0, 1.0])]
    )
    ylim = _compute_common_ylim(all_vals, pad_frac=0.06)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axhline(0.0, color="#666666", lw=0.9, ls="-", zorder=1)
    ax.axhline(1.0, color="#777777", lw=0.9, ls="--", zorder=1)
    ax.annotate(
        "완전 전가 (1.0)",
        xy=(0.15, 1.0),
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=8.5,
        color="#555555",
        va="bottom",
    )

    end_targets: dict[str, float] = {}
    for stage, _, _ in STAGES:
        cdf = curves[stage]
        h = cdf["h"].to_numpy(dtype=float)
        est = cdf["est"].to_numpy(dtype=float)
        lo = cdf["ci95_low"].to_numpy(dtype=float)
        hi = cdf["ci95_high"].to_numpy(dtype=float)
        color = STAGE_COLORS[stage]

        ax.fill_between(h, lo, hi, color=color, alpha=0.16, lw=0, zorder=2)
        ax.plot(h, est, color=color, lw=2.0, marker="o", ms=3.8, zorder=3)
        end_targets[stage] = float(est[-1])

    min_gap = (ylim[1] - ylim[0]) * 0.048
    label_y = _resolve_end_label_positions(end_targets, min_gap=min_gap)

    for stage, _, _ in STAGES:
        est_11 = end_targets[stage]
        ax.annotate(
            f"{STAGE_LABELS[stage]} {est_11:.3f}",
            xy=(11.0, est_11),
            xytext=(11.25, label_y[stage]),
            textcoords="data",
            fontsize=9,
            fontweight="bold",
            color=STAGE_COLORS[stage],
            va="center",
            ha="left",
            annotation_clip=False,
        )

    ax.set_xlim(-0.3, 13.8)
    ax.set_xticks(list(range(0, 12)))
    ax.set_ylim(*ylim)
    ax.set_xlabel("시차 h (개월)", fontsize=10)
    ax.set_ylabel("누적 전가율 ERPT(h)", fontsize=10)
    ax.set_title("원/달러 환율의 물가 단계별 누적 전가율 (2001-01~2025-12, 95% CI)", loc="left", fontsize=11, pad=8)
    ax.tick_params(labelsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return ylim


def _evaluate_h1_h2_for_maxlags(df: pd.DataFrame, maxlags: int) -> tuple[str, dict[str, str], dict[str, LinearCombResult]]:
    """지정된 HAC maxlags에서 ERPT(11) 및 H1·H2 판정을 계산한다(강건성 표 A2용)."""
    erpts: dict[str, LinearCombResult] = {}
    h2_verdicts: dict[str, str] = {}

    for stage, col, _ in STAGES:
        y, X = build_design(df, col, k=11, start_lag=0)
        res = fit_hac_ols(y, X, maxlags=maxlags)
        erpts[stage] = erpt_at(res, 11)
        s_lc = linear_combination(res, {f"er_L{i}": 1.0 for i in range(1, 12)})
        if stage == "IPI":
            b0_lc = linear_combination(res, {"er_L0": -1.0}, offset=1.0)
            h2_verdicts[stage] = verdict("H2", stage, [s_lc, b0_lc])
        else:
            h2_verdicts[stage] = verdict("H2", stage, [s_lc])

    y_d1, X_d1 = build_design(df, df["d_ln_IPI"] - df["d_ln_PPI"], k=11, start_lag=0)
    y_d2, X_d2 = build_design(df, df["d_ln_PPI"] - df["d_ln_CPI"], k=11, start_lag=0)
    lc_d1 = erpt_at(fit_hac_ols(y_d1, X_d1, maxlags=maxlags), 11)
    lc_d2 = erpt_at(fit_hac_ols(y_d2, X_d2, maxlags=maxlags), 11)
    h1_v = verdict("H1", "IPI>PPI>CPI", [lc_d1, lc_d2])
    return h1_v, h2_verdicts, erpts


def main() -> None:
    configure_console_utf8()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_panel_diff()

    # ────────────────────────────────────────────────────────────
    # 1. 기본 모형 추정 (IPI, PPI, CPI + 탐색 분석 CORE)
    # ────────────────────────────────────────────────────────────
    models = {}
    designs = {}
    curves: dict[str, pd.DataFrame] = {}
    vifs: dict[str, pd.Series] = {}

    for stage, col, _ in STAGES + [("CORE", "d_ln_CORE", "근원물가(CORE)")]:
        y, X = build_design(df, col, k=11, start_lag=0)
        res = fit_hac_ols(y, X, maxlags=12)
        models[stage] = res
        designs[stage] = (y, X)
        curves[stage] = erpt_curve(res, k=11, start_lag=0)
        if stage in ("IPI", "PPI", "CPI"):
            vifs[stage] = compute_er_vif(X)

    assert designs["IPI"][1].equals(designs["PPI"][1]) and designs["PPI"][1].equals(designs["CPI"][1])
    X_common = designs["IPI"][1]
    sample_str = f"{X_common.index.min()}~{X_common.index.max()}"
    n_obs = len(X_common)

    print("=" * 76)
    print(f"기본 모형(DL k=11, HAC lag 12) 추정 완료: 표본 {sample_str}, N={n_obs}")
    print("=" * 76)

    # ────────────────────────────────────────────────────────────
    # 2. 표 3 — 기본 모형 회귀 결과
    # ────────────────────────────────────────────────────────────
    excerpt_lags = {0, 1, 3, 6, 11}
    coef_specs: list[tuple[str, str, str]] = [("α (상수)", "const", "본문 발췌")]
    for i in range(12):
        scope = "본문 발췌" if i in excerpt_lags else "부록 전체"
        coef_specs.append((f"β_{i} (Δln E_{{t-{i}}})", f"er_L{i}", scope))
    for i in range(5):
        scope = "본문 발췌" if i == 0 else "부록 전체"
        coef_specs.append((f"γ_{i} (Δln OIL_{{t-{i}}})", f"oil_L{i}", scope))
    coef_specs.append(("δ (gap_c_{t-1})", "gap_L1", "본문 발췌"))

    t3_rows: list[dict[str, str]] = []
    for label, param_nm, scope in coef_specs:
        row: dict[str, str] = {"계수": label, "구분": scope}
        for stage, _, _ in STAGES:
            res = models[stage]
            est = float(res.params[param_nm])
            se = float(res.bse[param_nm])
            pv = float(res.pvalues[param_nm])
            row[stage] = fmt_coef_se(est, se, pv, digits=4)
            row[f"{stage}_est"] = f"{est:.6f}"
            row[f"{stage}_se"] = f"{se:.6f}"
            row[f"{stage}_p"] = f"{pv:.6f}"
        t3_rows.append(row)

    # 유가 누적합 Σγ_{0..4} 대표값 행 추가 (설계서 표 3: γ 대표값)
    oil_sum_row: dict[str, str] = {"계수": "Σγ_{0..4} (유가 누적)", "구분": "본문 발췌"}
    for stage, _, _ in STAGES:
        lc_oil = linear_combination(models[stage], {f"oil_L{i}": 1.0 for i in range(5)})
        oil_sum_row[stage] = fmt_coef_se(lc_oil.est, lc_oil.se, lc_oil.p_two_sided, digits=4)
        oil_sum_row[f"{stage}_est"] = f"{lc_oil.est:.6f}"
        oil_sum_row[f"{stage}_se"] = f"{lc_oil.se:.6f}"
        oil_sum_row[f"{stage}_p"] = f"{lc_oil.p_two_sided:.6f}"
    t3_rows.append(oil_sum_row)

    summary_rows = [
        ("월 더미 (2~12월)", {s: "포함 (11개)" for s, _, _ in STAGES}),
        ("N", {s: str(int(models[s].nobs)) for s, _, _ in STAGES}),
        ("R²", {s: f"{float(models[s].rsquared):.4f}" for s, _, _ in STAGES}),
        ("Adj. R²", {s: f"{float(models[s].rsquared_adj):.4f}" for s, _, _ in STAGES}),
        ("시차 k", {s: "11 (고정)" for s, _, _ in STAGES}),
        (
            "최대 VIF (환율 시차)",
            {
                s: f"{float(vifs[s].max()):.2f} ({vifs[s].idxmax()})"
                for s, _, _ in STAGES
            },
        ),
    ]
    for slabel, sdict in summary_rows:
        srow: dict[str, str] = {"계수": slabel, "구분": "모형 요약"}
        for stage, _, _ in STAGES:
            srow[stage] = sdict[stage]
            srow[f"{stage}_est"] = ""
            srow[f"{stage}_se"] = ""
            srow[f"{stage}_p"] = ""
        t3_rows.append(srow)

    note_t3 = (
        f"주: 괄호 안은 Newey-West HAC 표준오차(lag 12). *** p<0.01, ** p<0.05, * p<0.1(양측 검정). "
        f"월 더미 11개(2~12월) 포함, 시차 k=11 고정, 동시항 i=0 세 식 공통 포함, AR항 없음, "
        f"표본 {sample_str}(N={n_obs}). 본문 표 3 발췌 계수는 α, β_0, β_1, β_3, β_6, β_11, Σγ, δ."
    )
    out_t3 = TAB_DIR / "table3_baseline.csv"
    _append_note_and_save(pd.DataFrame(t3_rows), "계수", note_t3, out_t3)

    # ────────────────────────────────────────────────────────────
    # 3. 표 4 — 시차별 누적 전가율 (h = 0, 2, 3, 5, 6, 8, 11)
    # ────────────────────────────────────────────────────────────
    t4_rows: list[dict[str, str]] = []
    for h in TABLE4_HORIZONS:
        row = {"시차 h": str(h)}
        for stage, _, _ in STAGES:
            lc = erpt_at(models[stage], h)
            row[f"{stage} [95% CI]"] = fmt_est_ci(lc.est, lc.ci95_low, lc.ci95_high, digits=3)
            row[f"{stage} [90% CI]"] = fmt_est_ci(lc.est, lc.ci90_low, lc.ci90_high, digits=3)
            row[f"{stage}_est"] = f"{lc.est:.6f}"
            row[f"{stage}_se"] = f"{lc.se:.6f}"
            row[f"{stage}_ci95_low"] = f"{lc.ci95_low:.6f}"
            row[f"{stage}_ci95_high"] = f"{lc.ci95_high:.6f}"
            row[f"{stage}_ci90_low"] = f"{lc.ci90_low:.6f}"
            row[f"{stage}_ci90_high"] = f"{lc.ci90_high:.6f}"
        t4_rows.append(row)

    note_t4 = (
        f"주: ERPT(h) = Σ_{{i=0}}^{{h}} β_i. 대괄호는 선형결합 분산 c'Σc(Newey-West HAC, lag 12) 기준 신뢰구간. "
        f"월 더미 11개 포함, 시차 k=11 고정, 동시항 i=0 세 식 공통 포함, AR항 없음, 표본 {sample_str}(N={n_obs}). "
        f"판정 시차는 h*={H_STAR}(단측 5% 유의수준, 90% CI 대응). 환율 외생성 가정하 추정."
    )
    out_t4 = TAB_DIR / "table4_erpt.csv"
    _append_note_and_save(pd.DataFrame(t4_rows), "시차 h", note_t4, out_t4)

    # ────────────────────────────────────────────────────────────
    # 4. 표 4b (차분 회귀 H1) 및 H1·H2 판정 (table_H_verdict.csv)
    # ────────────────────────────────────────────────────────────
    y_d1, X_d1 = build_design(df, df["d_ln_IPI"] - df["d_ln_PPI"], k=11, start_lag=0)
    y_d2, X_d2 = build_design(df, df["d_ln_PPI"] - df["d_ln_CPI"], k=11, start_lag=0)
    res_d1 = fit_hac_ols(y_d1, X_d1, maxlags=12)
    res_d2 = fit_hac_ols(y_d2, X_d2, maxlags=12)

    lc_d1 = erpt_at(res_d1, H_STAR)
    lc_d2 = erpt_at(res_d2, H_STAR)

    erpt11_ipi = erpt_at(models["IPI"], H_STAR)
    erpt11_ppi = erpt_at(models["PPI"], H_STAR)
    erpt11_cpi = erpt_at(models["CPI"], H_STAR)

    diff_gap_1 = abs(lc_d1.est - (erpt11_ipi.est - erpt11_ppi.est))
    diff_gap_2 = abs(lc_d2.est - (erpt11_ppi.est - erpt11_cpi.est))
    assert diff_gap_1 < 1e-10 and diff_gap_2 < 1e-10

    h1_verdict = verdict("H1", "IPI>PPI>CPI", [lc_d1, lc_d2])

    t4b_rows = [
        {
            "통계량": "Δ1",
            "단계 비교": "IPI − PPI",
            "정의": "(Δln IPI − Δln PPI) 회귀의 Σ_{i=0}^{11} b_i",
            "값 [95% CI]": fmt_est_ci(lc_d1.est, lc_d1.ci95_low, lc_d1.ci95_high, digits=3),
            "값 [90% CI]": fmt_est_ci(lc_d1.est, lc_d1.ci90_low, lc_d1.ci90_high, digits=3),
            "추정치": f"{lc_d1.est:.6f}",
            "HAC SE": f"{lc_d1.se:.6f}",
            "단측 p": f"{lc_d1.p_greater:.6f}",
            "개별 추정 차이": f"{(erpt11_ipi.est - erpt11_ppi.est):.6f}",
            "일치 오차": f"{diff_gap_1:.2e}",
            "H1 판정": h1_verdict,
        },
        {
            "통계량": "Δ2",
            "단계 비교": "PPI − CPI",
            "정의": "(Δln PPI − Δln CPI) 회귀의 Σ_{i=0}^{11} b_i",
            "값 [95% CI]": fmt_est_ci(lc_d2.est, lc_d2.ci95_low, lc_d2.ci95_high, digits=3),
            "값 [90% CI]": fmt_est_ci(lc_d2.est, lc_d2.ci90_low, lc_d2.ci90_high, digits=3),
            "추정치": f"{lc_d2.est:.6f}",
            "HAC SE": f"{lc_d2.se:.6f}",
            "단측 p": f"{lc_d2.p_greater:.6f}",
            "개별 추정 차이": f"{(erpt11_ppi.est - erpt11_cpi.est):.6f}",
            "일치 오차": f"{diff_gap_2:.2e}",
            "H1 판정": h1_verdict,
        },
    ]
    note_t4b = (
        f"주: 세 식의 설계행렬 X가 동일하므로 차분 회귀 누적합은 개별 추정 ERPT(11) 차이와 정확히 같다. "
        f"표준오차는 차분 회귀의 Newey-West HAC(lag 12) c'Σc. H1 판정 규칙: Δ1>0 및 Δ2>0 모두 단측 5% 유의 시 성립, "
        f"하나만 양으로 유의하고 다른 하나가 비유의면 부분 성립, 어느 하나라도 음으로 유의면 역전, 둘 다 비유의면 불성립(환율 외생성 가정하)."
    )
    out_t4b = TAB_DIR / "table4b_diff.csv"
    _append_note_and_save(pd.DataFrame(t4b_rows), "통계량", note_t4b, out_t4b)

    verdict_rows: list[dict[str, str]] = [
        {
            "가설": "H1",
            "단계": "IPI−PPI",
            "통계량": "Δ1 = Σ_{i=0}^{11} b1_i",
            "값": f"{lc_d1.est:.6f}",
            "SE": f"{lc_d1.se:.6f}",
            "단측 p": f"{lc_d1.p_greater:.6f}",
            "규칙 문자열": "Δ1>0 & Δ2>0 단측 p<0.05 성립; 하나만 양 유의 부분 성립; 음 유의 역전",
            "판정": h1_verdict,
        },
        {
            "가설": "H1",
            "단계": "PPI−CPI",
            "통계량": "Δ2 = Σ_{i=0}^{11} b2_i",
            "값": f"{lc_d2.est:.6f}",
            "SE": f"{lc_d2.se:.6f}",
            "단측 p": f"{lc_d2.p_greater:.6f}",
            "규칙 문자열": "Δ1>0 & Δ2>0 단측 p<0.05 성립; 하나만 양 유의 부분 성립; 음 유의 역전",
            "판정": h1_verdict,
        },
    ]

    # H2 판정 (단계별: IPI는 S와 1-β0, PPI·CPI는 S)
    s_weights = {f"er_L{i}": 1.0 for i in range(1, 12)}
    for stage, _, _ in STAGES:
        res = models[stage]
        lc_s = linear_combination(res, s_weights)
        if stage == "IPI":
            lc_1mb0 = linear_combination(res, {"er_L0": -1.0}, offset=1.0)
            v_h2 = verdict("H2", "IPI", [lc_s, lc_1mb0])
            rule_ipi = "S>0 & 1−β0>0 단측 p<0.05 성립; 하나만 양 유의 부분 성립; S<0 유의 역전"
            verdict_rows.append(
                {
                    "가설": "H2",
                    "단계": "IPI",
                    "통계량": "S = Σ_{i=1}^{11} β_i",
                    "값": f"{lc_s.est:.6f}",
                    "SE": f"{lc_s.se:.6f}",
                    "단측 p": f"{lc_s.p_greater:.6f}",
                    "규칙 문자열": rule_ipi,
                    "판정": v_h2,
                }
            )
            verdict_rows.append(
                {
                    "가설": "H2",
                    "단계": "IPI",
                    "통계량": "1 − β_0",
                    "값": f"{lc_1mb0.est:.6f}",
                    "SE": f"{lc_1mb0.se:.6f}",
                    "단측 p": f"{lc_1mb0.p_greater:.6f}",
                    "규칙 문자열": rule_ipi,
                    "판정": v_h2,
                }
            )
        else:
            v_h2 = verdict("H2", stage, [lc_s])
            rule_other = "S>0 단측 p<0.05 성립; S<0 유의 역전; 그 외 불성립"
            verdict_rows.append(
                {
                    "가설": "H2",
                    "단계": stage,
                    "통계량": "S = Σ_{i=1}^{11} β_i",
                    "값": f"{lc_s.est:.6f}",
                    "SE": f"{lc_s.se:.6f}",
                    "단측 p": f"{lc_s.p_greater:.6f}",
                    "규칙 문자열": rule_other,
                    "판정": v_h2,
                }
            )

    out_verdict = TAB_DIR / "table_H_verdict.csv"
    verdict_df = upsert_verdict_rows(verdict_rows, out_verdict)

    # ────────────────────────────────────────────────────────────
    # 5. 표 6 — 총지수 vs 근원 CPI (탐색 분석 E1, 판정 없음)
    # ────────────────────────────────────────────────────────────
    y_cdiff, X_cdiff = build_design(df, df["d_ln_CPI"] - df["d_ln_CORE"], k=11, start_lag=0)
    res_cdiff = fit_hac_ols(y_cdiff, X_cdiff, maxlags=12)

    t6_rows: list[dict[str, str]] = []
    for h in TABLE6_HORIZONS:
        lc_cpi = erpt_at(models["CPI"], h)
        lc_core = erpt_at(models["CORE"], h)
        lc_diff = erpt_at(res_cdiff, h)
        t6_rows.append(
            {
                "시차 h": str(h),
                "CPI 총지수 [95% CI]": fmt_est_ci(lc_cpi.est, lc_cpi.ci95_low, lc_cpi.ci95_high, digits=3),
                "근원 CPI [95% CI]": fmt_est_ci(lc_core.est, lc_core.ci95_low, lc_core.ci95_high, digits=3),
                "차이(CPI−CORE) [95% CI]": fmt_est_ci(lc_diff.est, lc_diff.ci95_low, lc_diff.ci95_high, digits=3),
                "CPI 총지수 [90% CI]": fmt_est_ci(lc_cpi.est, lc_cpi.ci90_low, lc_cpi.ci90_high, digits=3),
                "근원 CPI [90% CI]": fmt_est_ci(lc_core.est, lc_core.ci90_low, lc_core.ci90_high, digits=3),
                "차이(CPI−CORE) [90% CI]": fmt_est_ci(lc_diff.est, lc_diff.ci90_low, lc_diff.ci90_high, digits=3),
                "CPI_est": f"{lc_cpi.est:.6f}",
                "CPI_se": f"{lc_cpi.se:.6f}",
                "CORE_est": f"{lc_core.est:.6f}",
                "CORE_se": f"{lc_core.se:.6f}",
                "DIFF_est": f"{lc_diff.est:.6f}",
                "DIFF_se": f"{lc_diff.se:.6f}",
            }
        )
    note_t6 = (
        f"주: 근원 CPI(E1)는 탐색 분석으로 가설 판정을 하지 않는다. 근원 품목으로의 전가이며 "
        f"수입 공산품의 직접 전가와 2차 파급효과가 구분되지 않는다. 차이는 (Δln CPI − Δln CORE) 차분 회귀 기준, "
        f"표본 {sample_str}(N={n_obs}), Newey-West HAC(lag 12)."
    )
    out_t6 = TAB_DIR / "table6_core.csv"
    _append_note_and_save(pd.DataFrame(t6_rows), "시차 h", note_t6, out_t6)

    # ────────────────────────────────────────────────────────────
    # 6. 강건성 변형 6종 계산 및 부록 표 A2, 표 7 생성
    # ────────────────────────────────────────────────────────────
    # (1) AR(2) 누적 IRF(11)
    ar2_res: dict[str, LinearCombResult] = {}
    for stage, col, _ in STAGES:
        y_ar, X_ar = build_design(df, col, k=11, start_lag=0, ar_lags=2)
        res_ar = fit_hac_ols(y_ar, X_ar, maxlags=12)
        ar2_res[stage] = ar_cumulative_irf(res_ar, h=11, k=11, start_lag=0, ar_lags=2)

    # (2) PPI·CPI i >= 1 (동시항 제외)
    lag1_res: dict[str, LinearCombResult] = {}
    for stage, col in [("PPI", "d_ln_PPI"), ("CPI", "d_ln_CPI")]:
        y_l1, X_l1 = build_design(df, col, k=11, start_lag=1)
        res_l1 = fit_hac_ols(y_l1, X_l1, maxlags=12)
        lag1_res[stage] = erpt_at(res_l1, 11, start_lag=1)

    # (3) k = 23 사양: 꼬리 합 Σ_{i=12}^{23} β_i 및 ERPT(14) = Σ_{i=0}^{14} β_i (T=288)
    k23_tail: dict[str, LinearCombResult] = {}
    k23_erpt14: dict[str, LinearCombResult] = {}
    tail_weights = {f"er_L{i}": 1.0 for i in range(12, 24)}
    n_k23 = 0
    sample_k23 = ""
    for stage, col, _ in STAGES:
        y_23, X_23 = build_design(df, col, k=23, start_lag=0)
        n_k23 = len(y_23)
        sample_k23 = f"{X_23.index.min()}~{X_23.index.max()}"
        res_23 = fit_hac_ols(y_23, X_23, maxlags=12)
        k23_tail[stage] = linear_combination(res_23, tail_weights)
        k23_erpt14[stage] = erpt_at(res_23, 14, start_lag=0)

    # (4) HAC lag 6 과 18
    h1_lag6, h2_lag6, erpt_lag6 = _evaluate_h1_h2_for_maxlags(df, maxlags=6)
    h1_lag18, h2_lag18, erpt_lag18 = _evaluate_h1_h2_for_maxlags(df, maxlags=18)

    # (5) 콜금리 통제: ΔR_{t-1} (d_CALL 1기 시차)
    call_res: dict[str, LinearCombResult] = {}
    for stage, col, _ in STAGES:
        y_c, X_c = build_design(df, col, k=11, start_lag=0, extra_lags={"d_CALL": [1]})
        res_c = fit_hac_ols(y_c, X_c, maxlags=12)
        call_res[stage] = erpt_at(res_c, 11)

    # (6) 환율 대체: NEER (d_ln_NEER_adj)
    neer_res: dict[str, LinearCombResult] = {}
    for stage, col, _ in STAGES:
        y_n, X_n = build_design(df, col, k=11, start_lag=0, er_col="d_ln_NEER_adj")
        res_n = fit_hac_ols(y_n, X_n, maxlags=12)
        neer_res[stage] = erpt_at(res_n, 11)

    # 기본 모형의 H2 판정 요약 문자열
    _, h2_base, erpt_base = _evaluate_h1_h2_for_maxlags(df, maxlags=12)

    def _a2_row(
        spec_name: str,
        sample_n: str,
        stat_desc: str,
        res_map: dict[str, LinearCombResult | None],
        remark: str = "",
    ) -> dict[str, str]:
        r: dict[str, str] = {
            "변형": spec_name,
            "표본(N)": sample_n,
            "통계량": stat_desc,
        }
        for st, _, _ in STAGES:
            lc_item = res_map.get(st)
            if lc_item is None:
                r[f"{st} [95% CI]"] = "—"
                r[f"{st}_est"] = ""
                r[f"{st}_se"] = ""
            else:
                r[f"{st} [95% CI]"] = fmt_est_ci(lc_item.est, lc_item.ci95_low, lc_item.ci95_high, digits=3)
                r[f"{st}_est"] = f"{lc_item.est:.6f}"
                r[f"{st}_se"] = f"{lc_item.se:.6f}"
        r["판정·비고"] = remark
        return r

    a2_rows = [
        _a2_row(
            "기본 모형 (DL k=11, i=0..11, HAC lag 12)",
            f"{sample_str} ({n_obs})",
            "ERPT(11) = Σ_{i=0}^{11} β_i",
            {"IPI": erpt_base["IPI"], "PPI": erpt_base["PPI"], "CPI": erpt_base["CPI"]},
            f"H1:{h1_verdict} | H2(IPI:{h2_base['IPI']}, PPI:{h2_base['PPI']}, CPI:{h2_base['CPI']})",
        ),
        _a2_row(
            "1. + AR(2) 추가, 누적 IRF(11)",
            f"{sample_str} ({n_obs})",
            "r_11 = b_11 + ρ_1 r_10 + ρ_2 r_9 (delta SE)",
            {"IPI": ar2_res["IPI"], "PPI": ar2_res["PPI"], "CPI": ar2_res["CPI"]},
            "물가 관성 통제",
        ),
        _a2_row(
            "2. PPI·CPI 동시항 제외 (i >= 1)",
            f"{sample_str} ({n_obs})",
            "Σ_{i=1}^{11} β_i",
            {"IPI": None, "PPI": lag1_res["PPI"], "CPI": lag1_res["CPI"]},
            "월중 조사 당월 혼입 제거",
        ),
        _a2_row(
            "3a. k=23 확장: 12~23개월 꼬리 합",
            f"{sample_k23} ({n_k23})",
            "Σ_{i=12}^{23} β_i",
            {"IPI": k23_tail["IPI"], "PPI": k23_tail["PPI"], "CPI": k23_tail["CPI"]},
            "1년 이후 추가 전가 크기 점검",
        ),
        _a2_row(
            "3b. k=23 확장: ERPT(14)",
            f"{sample_k23} ({n_k23})",
            "Σ_{i=0}^{14} β_i",
            {"IPI": k23_erpt14["IPI"], "PPI": k23_erpt14["PPI"], "CPI": k23_erpt14["CPI"]},
            "Campa & Goldberg(2002) 장기(5분기=15개월) 참고 비교용",
        ),
        _a2_row(
            "4a. HAC 대역폭 변경: lag 6",
            f"{sample_str} ({n_obs})",
            "ERPT(11) (HAC lag 6 SE)",
            {"IPI": erpt_lag6["IPI"], "PPI": erpt_lag6["PPI"], "CPI": erpt_lag6["CPI"]},
            f"H1:{h1_lag6} | H2(IPI:{h2_lag6['IPI']}, PPI:{h2_lag6['PPI']}, CPI:{h2_lag6['CPI']})",
        ),
        _a2_row(
            "4b. HAC 대역폭 변경: lag 18",
            f"{sample_str} ({n_obs})",
            "ERPT(11) (HAC lag 18 SE)",
            {"IPI": erpt_lag18["IPI"], "PPI": erpt_lag18["PPI"], "CPI": erpt_lag18["CPI"]},
            f"H1:{h1_lag18} | H2(IPI:{h2_lag18['IPI']}, PPI:{h2_lag18['PPI']}, CPI:{h2_lag18['CPI']})",
        ),
        _a2_row(
            "5. + 콜금리 통제 (ΔR_{t-1})",
            f"{sample_str} ({n_obs})",
            "ERPT(11) (d_CALL_{t-1} 추가)",
            {"IPI": call_res["IPI"], "PPI": call_res["PPI"], "CPI": call_res["CPI"]},
            "통화정책 반응(1기 시차) 통제",
        ),
        _a2_row(
            "6. 환율 → NEER (부호 반전)",
            f"{sample_str} ({n_obs})",
            "ERPT(11) (d_ln_NEER_adj)",
            {"IPI": neer_res["IPI"], "PPI": neer_res["PPI"], "CPI": neer_res["CPI"]},
            "실효환율 대체(상승=원화 절하로 부호 정렬)",
        ),
    ]
    note_a2 = (
        "주: 모든 강건성 변형은 가설 판정에 사용하지 않으며 기본 모형 추정치의 민감도 점검용이다. "
        "콜금리 통제 사양은 연구계획서에 따라 ΔR_{t-1}(d_CALL 1기 시차) 하나만 추가했다."
    )
    out_a2 = TAB_DIR / "tableA2_robustness.csv"
    _append_note_and_save(pd.DataFrame(a2_rows), "변형", note_a2, out_a2)

    # ────────────────────────────────────────────────────────────
    # 7. 표 7 — 선행연구 비교
    # ────────────────────────────────────────────────────────────
    erpt2_ipi = erpt_at(models["IPI"], 2)
    erpt2_ppi = erpt_at(models["PPI"], 2)
    erpt2_cpi = erpt_at(models["CPI"], 2)

    t7_rows = [
        {
            "연구": "본 연구 (주 사양, h=11)",
            "대상": "한국",
            "기간": f"{sample_str} (T={n_obs})",
            "주기": "월별",
            "대응 시차": "12개월 (h=11, 김기호 k=3 대응)",
            "수입물가(IPI)": fmt_est_ci(erpt11_ipi.est, erpt11_ipi.ci95_low, erpt11_ipi.ci95_high, digits=3),
            "생산자물가(PPI)": fmt_est_ci(erpt11_ppi.est, erpt11_ppi.ci95_low, erpt11_ppi.ci95_high, digits=3),
            "소비자물가(CPI)": fmt_est_ci(erpt11_cpi.est, erpt11_cpi.ci95_low, erpt11_cpi.ci95_high, digits=3),
            "참고(k=23 사양 ERPT(14))": (
                f"IPI {fmt_est_ci(k23_erpt14['IPI'].est, k23_erpt14['IPI'].ci95_low, k23_erpt14['IPI'].ci95_high, 3)} / "
                f"PPI {k23_erpt14['PPI'].est:.3f} / CPI {k23_erpt14['CPI'].est:.3f}"
            ),
        },
        {
            "연구": "본 연구 (단기 대응, h=2)",
            "대상": "한국",
            "기간": f"{sample_str} (T={n_obs})",
            "주기": "월별",
            "대응 시차": "3개월 (h=2, C&G 단기·김기호 k=0 대응)",
            "수입물가(IPI)": fmt_est_ci(erpt2_ipi.est, erpt2_ipi.ci95_low, erpt2_ipi.ci95_high, digits=3),
            "생산자물가(PPI)": fmt_est_ci(erpt2_ppi.est, erpt2_ppi.ci95_low, erpt2_ppi.ci95_high, digits=3),
            "소비자물가(CPI)": fmt_est_ci(erpt2_cpi.est, erpt2_cpi.ci95_low, erpt2_cpi.ci95_high, digits=3),
            "참고(k=23 사양 ERPT(14))": "—",
        },
        {
            "연구": "김기호 (2012, BOK 경제리뷰 2012-14)",
            "대상": "한국",
            "기간": "1991–2012 (2000년대 하위표본)",
            "주기": "분기",
            "대응 시차": "4분기 (k=3 → h=11)",
            "수입물가(IPI)": "—",
            "생산자물가(PPI)": "비교 제외(지수 정의 상이)",
            "소비자물가(CPI)": "0.10 (p17; 표 12는 0.12)",
            "참고(k=23 사양 ERPT(14))": "—",
        },
        {
            "연구": "Campa & Goldberg (2002, NBER WP 8934)",
            "대상": "OECD 25개국 평균",
            "기간": "1975–1999",
            "주기": "분기",
            "대응 시차": "단기 1분기(h=2) / 장기 5분기(h=14)",
            "수입물가(IPI)": "단기 0.61 (h=2 대응) / 장기 0.77 (h=14 대응, p10)",
            "생산자물가(PPI)": "—",
            "소비자물가(CPI)": "—",
            "참고(k=23 사양 ERPT(14))": (
                f"본 연구 IPI h=14 참고: {fmt_est_ci(k23_erpt14['IPI'].est, k23_erpt14['IPI'].ci95_low, k23_erpt14['IPI'].ci95_high, 3)}"
            ),
        },
        {
            "연구": "Campa & Goldberg (2002, NBER WP 8934)",
            "대상": "미국",
            "기간": "1975–1999",
            "주기": "분기",
            "대응 시차": "단기 1분기(h=2) / 장기 5분기(h=14)",
            "수입물가(IPI)": "단기 0.26 (h=2 대응) / 장기 0.41 (h=14 대응, p11)",
            "생산자물가(PPI)": "—",
            "소비자물가(CPI)": "—",
            "참고(k=23 사양 ERPT(14))": "—",
        },
        {
            "연구": "Goldberg & Knetter (1997, JEL / NBER w5862)",
            "대상": "미국향 선적 서베이",
            "기간": "서베이",
            "주기": "—",
            "대응 시차": "1년 미만 (h <= 11, w5862 p3)",
            "수입물가(IPI)": "중앙값 약 0.50",
            "생산자물가(PPI)": "—",
            "소비자물가(CPI)": "—",
            "참고(k=23 사양 ERPT(14))": "—",
        },
    ]
    note_t7 = (
        f"주: 1) 자료 주기·표본 기간·통제변수 구성이 달라 직접 비교가 아닌 참고 수준이다. "
        f"2) 본 연구 주 사양은 k=11 고정 모형의 h=11(12개월) 값이며, 참고 열의 ERPT(14)는 강건성 k=23 사양"
        f"({sample_k23}, T={n_k23})의 15개월 누적 전가율로 기본 사양과 시차 정의 및 표본이 다르다. "
        f"3) 김기호(2012)의 생산자물가 전가율(55%, p15)은 가공단계별 생산자물가지수 기준이므로 본 연구의 PPI 총지수(404Y014)와 비교하지 않는다."
    )
    out_t7 = TAB_DIR / "table7_comparison.csv"
    _append_note_and_save(pd.DataFrame(t7_rows), "연구", note_t7, out_t7)

    # ────────────────────────────────────────────────────────────
    # 8. 그림 3 — 단계별 누적 전가율 곡선
    # ────────────────────────────────────────────────────────────
    out_fig3 = FIG_DIR / "fig3_erpt.png"
    fig3_ylim = plot_fig3(
        {st: curves[st] for st, _, _ in STAGES},
        out_fig3,
    )

    # 콘솔 요약 출력
    print("\n[표 4 요약 — ERPT(11)]")
    for st, _, _ in STAGES:
        lc = erpt_at(models[st], 11)
        b0 = float(models[st].params["er_L0"])
        print(
            f"  {st:<4} β0={b0:.4f} | ERPT(11)={lc.est:.4f} (SE={lc.se:.4f}) "
            f"95% CI [{lc.ci95_low:.4f}, {lc.ci95_high:.4f}]"
        )
    print("\n[H1·H2 판정표]")
    print(verdict_df.to_string(index=False))
    print(f"\n[그림 3 y축 범위] [{fig3_ylim[0]:.4f}, {fig3_ylim[1]:.4f}]")
    print(f"저장 완료: {out_t3.name}, {out_t4.name}, {out_t4b.name}, {out_verdict.name}, {out_t6.name}, {out_t7.name}, {out_a2.name}, {out_fig3.name}")


if __name__ == "__main__":
    main()
