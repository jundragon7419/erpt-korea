"""환율 전가율(ERPT) 분석 공통 모형 모듈.

설계행렬 생성(시차 shift 후 dropna, 결측 보간 금지), Newey-West HAC OLS 추정,
선형결합 추정치·표준오차(c'Σc)·단측 p값, AR(p) 누적 IRF(delta method)를 제공한다.
기준 문서: docs/hypotheses.md, docs/erpt_analysis_spec.md
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
PANEL_DIFF_PATH = ROOT / "data" / "processed" / "panel_diff.csv"

Z_95 = float(norm.ppf(0.975))
Z_90 = float(norm.ppf(0.95))


@dataclass(frozen=True)
class LinearCombResult:
    """계수 선형결합(c0 + c'θ) 추정치, HAC 표준오차, 검정통계량 및 신뢰구간."""

    est: float
    se: float
    z: float
    p_two_sided: float
    p_greater: float
    p_less: float
    ci95_low: float
    ci95_high: float
    ci90_low: float
    ci90_high: float


def load_panel_diff(path: Path | None = None) -> pd.DataFrame:
    """전처리된 로그차분 패널(panel_diff.csv)을 월별 PeriodIndex로 적재한다."""
    target = PANEL_DIFF_PATH if path is None else path
    df = pd.read_csv(target, index_col="date", encoding="utf-8-sig")
    df.index = pd.PeriodIndex(df.index, freq="M")
    return df


def _validate_series_no_internal_na(s: pd.Series, name: str) -> None:
    if s.isna().any():
        missing_dates = [str(idx) for idx in s.index[s.isna()][:5]]
        raise ValueError(
            f"원계열 '{name}'에 결측이 포함되어 있습니다(결측 보간 금지): {missing_dates}"
        )


def _validate_contiguous_monthly_index(idx: pd.PeriodIndex) -> None:
    if len(idx) <= 1:
        return
    ordinals = idx.asi8
    if not np.all(np.diff(ordinals) == 1):
        raise ValueError("월별 시계열 인덱스가 연속적이지 않습니다. shift 전에 시계열 정합을 확인하세요.")


def build_design(
    df: pd.DataFrame,
    dep: str | pd.Series,
    *,
    k: int = 11,
    start_lag: int = 0,
    er_col: str = "d_ln_ER",
    oil_col: str = "d_ln_OIL",
    oil_lags: int = 4,
    gap_col: str = "gap_c",
    gap_lag: int | None = 1,
    ar_lags: int = 0,
    extra_lags: Mapping[str, Sequence[int]] | None = None,
    interact_from: str | None = None,
    seasonal: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """시차 변수를 shift로 먼저 생성한 뒤 dropna하여 (y, X)를 반환한다.

    Parameters
    ----------
    df : pd.DataFrame
        월별 PeriodIndex를 가진 데이터프레임.
    dep : str | pd.Series
        종속변수 열 이름 또는 df.index와 정렬된 Series(차분 회귀용).
    k : int
        환율 최대 시차 (기본 11).
    start_lag : int
        환율 시작 시차 (기본 0; PPI·CPI 동시항 제외 강건성에서는 1).
    er_col : str
        환율 변화율 열 이름 (기본 'd_ln_ER'; NEER 강건성에서는 'd_ln_NEER_adj').
    oil_col : str
        유가 변화율 열 이름.
    oil_lags : int
        유가 시차 0..oil_lags (기본 4).
    gap_col : str
        산출갭 열 이름.
    gap_lag : int | None
        산출갭 시차 (기본 1 -> gap_c_{t-1}).
    ar_lags : int
        종속변수 자기시차 개수 (기본 0; AR(2) 강건성에서는 2).
    extra_lags : Mapping[str, Sequence[int]] | None
        추가 통제변수 시차 매핑 (예: {'d_CALL': [1]}).
    interact_from : str | None
        구조변화 기점 문자열(예: '2016-01'). 지정 시 월 더미를 제외한 모든 변수와
        D_t = 1{t >= interact_from}의 교차항을 추가한다.
    seasonal : bool
        2~12월 월 더미 11개 포함 여부 (기본 True).
    """
    if not isinstance(df.index, pd.PeriodIndex):
        raise TypeError("df.index는 월별 pd.PeriodIndex여야 합니다.")
    _validate_contiguous_monthly_index(df.index)
    if start_lag < 0 or k < start_lag:
        raise ValueError(f"유효하지 않은 환율 시차 범위입니다: start_lag={start_lag}, k={k}")

    if isinstance(dep, str):
        y_raw = df[dep].astype(float)
        dep_name = dep
    else:
        y_raw = dep.reindex(df.index).astype(float)
        dep_name = dep.name or "y"

    _validate_series_no_internal_na(y_raw, str(dep_name))
    _validate_series_no_internal_na(df[er_col], er_col)
    if oil_lags >= 0:
        _validate_series_no_internal_na(df[oil_col], oil_col)
    if gap_lag is not None:
        _validate_series_no_internal_na(df[gap_col], gap_col)
    if extra_lags:
        for col in extra_lags:
            _validate_series_no_internal_na(df[col], col)

    cols: dict[str, pd.Series] = {
        "const": pd.Series(1.0, index=df.index),
    }

    if ar_lags > 0:
        for j in range(1, ar_lags + 1):
            cols[f"ar_L{j}"] = y_raw.shift(j)

    for i in range(start_lag, k + 1):
        cols[f"er_L{i}"] = df[er_col].astype(float).shift(i)

    for i in range(0, oil_lags + 1):
        cols[f"oil_L{i}"] = df[oil_col].astype(float).shift(i)

    if gap_lag is not None:
        cols[f"gap_L{gap_lag}"] = df[gap_col].astype(float).shift(gap_lag)

    if extra_lags:
        for col, lags in extra_lags.items():
            s_col = df[col].astype(float)
            for lag in lags:
                cols[f"{col}_L{lag}"] = s_col.shift(lag)

    if interact_from is not None:
        break_period = pd.Period(interact_from, freq="M")
        d_series = pd.Series((df.index >= break_period).astype(float), index=df.index)
        non_const_keys = [c for c in cols.keys() if c != "const"]
        cols["D"] = d_series
        for c in non_const_keys:
            cols[f"D_{c}"] = cols[c] * d_series

    if seasonal:
        for m in range(2, 13):
            cols[f"M_{m}"] = pd.Series((df.index.month == m).astype(float), index=df.index)

    design_all = pd.DataFrame(cols, index=df.index)
    combined = pd.concat([y_raw.rename("__y__"), design_all], axis=1).dropna()

    y_clean = combined["__y__"].rename(dep_name)
    X_clean = combined.drop(columns=["__y__"])
    _validate_contiguous_monthly_index(pd.PeriodIndex(X_clean.index, freq="M"))
    return y_clean, X_clean


def fit_hac_ols(
    y: pd.Series,
    X: pd.DataFrame,
    *,
    maxlags: int = 12,
) -> RegressionResultsWrapper:
    """OLS 추정 후 Newey-West HAC(lag=maxlags) 공분산을 적용해 반환한다."""
    y_num = pd.Series(y.to_numpy(dtype=float), index=y.index.astype(str), name=y.name)
    X_num = pd.DataFrame(
        X.to_numpy(dtype=float),
        index=X.index.astype(str),
        columns=X.columns,
    )
    return sm.OLS(y_num, X_num).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def one_sided_pvalue(
    est: float,
    se: float,
    direction: Literal["greater", "less"] = "greater",
) -> float:
    """단측 검정 p값(표준정규분포 기준). 성립 방향일수록 작은 p를 반환한다.

    direction='greater': 대립가설 H1: θ > 0 -> p = 1 - Φ(est / se)
    direction='less'   : 대립가설 H1: θ < 0 -> p = Φ(est / se)
    """
    if se <= 0 or np.isnan(se):
        raise ValueError(f"표준오차는 양수여야 합니다: se={se}")
    z = est / se
    if direction == "greater":
        return float(norm.sf(z))
    if direction == "less":
        return float(norm.cdf(z))
    raise ValueError(f"지원하지 않는 direction입니다: {direction}")


def _make_Result(est: float, se: float) -> LinearCombResult:
    if se <= 0 or np.isnan(se):
        raise ValueError(f"표준오차는 양수여야 합니다: se={se}")
    z = est / se
    p_two = float(2.0 * norm.sf(abs(z)))
    p_gt = one_sided_pvalue(est, se, "greater")
    p_lt = one_sided_pvalue(est, se, "less")
    return LinearCombResult(
        est=est,
        se=se,
        z=z,
        p_two_sided=p_two,
        p_greater=p_gt,
        p_less=p_lt,
        ci95_low=est - Z_95 * se,
        ci95_high=est + Z_95 * se,
        ci90_low=est - Z_90 * se,
        ci90_high=est + Z_90 * se,
    )


def linear_combination(
    res: RegressionResultsWrapper,
    weights: Mapping[str, float] | Sequence[float] | np.ndarray,
    *,
    offset: float = 0.0,
) -> LinearCombResult:
    """선형결합 offset + c'θ 의 추정치와 HAC 표준오차 sqrt(c'Σc)를 계산한다."""
    params = res.params
    cov = res.cov_params()
    names = list(params.index)

    if isinstance(weights, Mapping):
        unknown = set(weights.keys()) - set(names)
        if unknown:
            raise KeyError(f"모형에 없는 계수 이름입니다: {sorted(unknown)}")
        c = np.array([float(weights.get(nm, 0.0)) for nm in names], dtype=float)
    else:
        c = np.asarray(weights, dtype=float)
        if c.shape != (len(names),):
            raise ValueError(f"가중치 벡터 길이 불일치: {c.shape} vs ({len(names)},)")

    theta = params.to_numpy(dtype=float)
    sigma = cov.to_numpy(dtype=float)
    est = float(offset + c @ theta)
    var = float(c @ sigma @ c)
    if var < 0 and var > -1e-15:
        var = 0.0
    se = float(np.sqrt(var))
    return _make_Result(est, se)


def erpt_at(
    res: RegressionResultsWrapper,
    h: int,
    *,
    start_lag: int = 0,
    prefix: str = "er_L",
) -> LinearCombResult:
    """시차 h에서의 누적 전가율 ERPT(h) = Σ_{i=start_lag}^{h} β_i 및 c'Σc 표준오차."""
    if h < start_lag:
        raise ValueError(f"h({h})는 start_lag({start_lag}) 이상이어야 합니다.")
    weights = {f"{prefix}{i}": 1.0 for i in range(start_lag, h + 1)}
    return linear_combination(res, weights)


def erpt_curve(
    res: RegressionResultsWrapper,
    *,
    k: int = 11,
    start_lag: int = 0,
    prefix: str = "er_L",
) -> pd.DataFrame:
    """h = start_lag .. k 구간의 누적 전가율과 SE, 95%·90% CI 표를 반환한다."""
    rows = []
    for h in range(start_lag, k + 1):
        lc = erpt_at(res, h, start_lag=start_lag, prefix=prefix)
        rows.append(
            {
                "h": h,
                "est": lc.est,
                "se": lc.se,
                "z": lc.z,
                "p_two_sided": lc.p_two_sided,
                "p_greater": lc.p_greater,
                "ci95_low": lc.ci95_low,
                "ci95_high": lc.ci95_high,
                "ci90_low": lc.ci90_low,
                "ci90_high": lc.ci90_high,
            }
        )
    return pd.DataFrame(rows)


def wald_joint_zero(
    res: RegressionResultsWrapper,
    param_names: Sequence[str],
) -> tuple[float, float, int]:
    """지정된 계수들이 동시에 0이라는 결합 귀무가설의 HAC Wald χ² 통계량, p값, 자유도."""
    names = list(res.params.index)
    unknown = set(param_names) - set(names)
    if unknown:
        raise KeyError(f"모형에 없는 계수 이름입니다: {sorted(unknown)}")

    R = np.zeros((len(param_names), len(names)), dtype=float)
    for row_idx, target in enumerate(param_names):
        R[row_idx, names.index(target)] = 1.0

    w = res.wald_test(R, use_f=False, scalar=True)
    return float(w.statistic), float(w.pvalue), len(param_names)


def compute_er_vif(X: pd.DataFrame, *, prefix: str = "er_L") -> pd.Series:
    """전체 설계행렬 X에서 환율 시차 열들의 VIF를 계산한다."""
    mat = X.to_numpy(dtype=float)
    cols = list(X.columns)
    vifs = {}
    for idx, col in enumerate(cols):
        if col.startswith(prefix):
            vifs[col] = float(variance_inflation_factor(mat, idx))
    return pd.Series(vifs, name="VIF")


def _eval_ar_cum_irf_from_theta(
    theta: np.ndarray,
    names: Sequence[str],
    *,
    h: int,
    k: int,
    start_lag: int,
    ar_lags: int,
    er_prefix: str = "er_L",
    ar_prefix: str = "ar_L",
) -> tuple[float, np.ndarray]:
    """점화식 r_s = b_s + Σ_{j=1}^{p} ρ_j r_{s-j} 와 해석적 야코비안 ∂r_h/∂θ 계산."""
    name_to_idx = {nm: idx for idx, nm in enumerate(names)}
    ar_indices = [name_to_idx[f"{ar_prefix}{j}"] for j in range(1, ar_lags + 1)]
    rhos = [float(theta[idx]) for idx in ar_indices]

    n_params = len(theta)
    r_hist: list[float] = []
    g_hist: list[np.ndarray] = []

    for s in range(0, h + 1):
        b_s = 0.0
        g_s = np.zeros(n_params, dtype=float)
        upper = min(s, k)
        for i in range(start_lag, upper + 1):
            idx_b = name_to_idx[f"{er_prefix}{i}"]
            b_s += float(theta[idx_b])
            g_s[idx_b] += 1.0

        r_s = b_s
        for j in range(1, ar_lags + 1):
            if s - j >= 0:
                prev_r = r_hist[s - j]
                prev_g = g_hist[s - j]
                rho_j = rhos[j - 1]
                idx_rho_j = ar_indices[j - 1]
                r_s += rho_j * prev_r
                g_s += rho_j * prev_g
                g_s[idx_rho_j] += prev_r

        r_hist.append(r_s)
        g_hist.append(g_s)

    return r_hist[h], g_hist[h]


def ar_cumulative_irf(
    res: RegressionResultsWrapper,
    h: int = 11,
    *,
    k: int = 11,
    start_lag: int = 0,
    ar_lags: int = 2,
    er_prefix: str = "er_L",
    ar_prefix: str = "ar_L",
) -> LinearCombResult:
    """AR(p) 포함 사양의 누적 IRF(h) 및 delta method 표준오차를 계산한다.

    점화식: r_s = b_s + ρ_1 r_{s-1} + ρ_2 r_{s-2} (b_s = Σ_{i=start_lag}^{min(s,k)} β_i, s<0일 때 r_s=0)
    """
    if h < 0:
        raise ValueError(f"시차 h는 0 이상이어야 합니다: h={h}")
    names = list(res.params.index)
    theta = res.params.to_numpy(dtype=float)
    sigma = res.cov_params().to_numpy(dtype=float)

    est, grad = _eval_ar_cum_irf_from_theta(
        theta,
        names,
        h=h,
        k=k,
        start_lag=start_lag,
        ar_lags=ar_lags,
        er_prefix=er_prefix,
        ar_prefix=ar_prefix,
    )
    var = float(grad @ sigma @ grad)
    if var < 0 and var > -1e-15:
        var = 0.0
    se = float(np.sqrt(var))
    return _make_Result(est, se)


if __name__ == "__main__":
    import io
    import sys

    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    _df = load_panel_diff()
    _y, _X = build_design(_df, "d_ln_IPI", k=11, start_lag=0)
    print(f"model.py 점검 완료: 표본 {_X.index.min()}~{_X.index.max()}, T={len(_y)}, 설명변수 {_X.shape[1]}개")

