"""src/model.py 단위 테스트."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
     _eval_ar_cum_irf_from_theta,
    ar_cumulative_irf,
    build_design,
    erpt_at,
    fit_hac_ols,
    linear_combination,
    load_panel_diff,
    one_sided_pvalue,
)


@pytest.fixture(scope="module")
def panel_diff():
    return load_panel_diff()


def test_common_sample_size_k11_and_k23(panel_diff):
    """공통 표본: k=11이면 T=300(2001-01~2025-12), k=23이면 T=288(2002-01~2025-12)."""
    for col in ("d_ln_IPI", "d_ln_PPI", "d_ln_CPI", "d_ln_CORE"):
        y11, X11 = build_design(panel_diff, col, k=11, start_lag=0)
        assert len(y11) == 300
        assert len(X11) == 300
        assert str(X11.index.min()) == "2001-01"
        assert str(X11.index.max()) == "2025-12"
        # 파라미터 30개: 상수 1 + 환율 12 + 유가 5 + gap 1 + 월더미 11
        assert X11.shape[1] == 30

    y23, X23 = build_design(panel_diff, "d_ln_IPI", k=23, start_lag=0)
    assert len(y23) == 288
    assert len(X23) == 288
    assert str(X23.index.min()) == "2002-01"
    assert str(X23.index.max()) == "2025-12"


def test_diff_regression_matches_individual_erpt(panel_diff):
    """차분 회귀의 Σβ_{0..11}가 개별 추정 ERPT(11) 차이와 1e-10 안에서 일치한다."""
    y_ipi, X_ipi = build_design(panel_diff, "d_ln_IPI", k=11)
    y_ppi, X_ppi = build_design(panel_diff, "d_ln_PPI", k=11)
    y_cpi, X_cpi = build_design(panel_diff, "d_ln_CPI", k=11)

    # 세 식의 설계행렬 X 동일성 확인
    assert X_ipi.equals(X_ppi)
    assert X_ppi.equals(X_cpi)

    res_ipi = fit_hac_ols(y_ipi, X_ipi, maxlags=12)
    res_ppi = fit_hac_ols(y_ppi, X_ppi, maxlags=12)
    res_cpi = fit_hac_ols(y_cpi, X_cpi, maxlags=12)

    erpt_ipi = erpt_at(res_ipi, 11).est
    erpt_ppi = erpt_at(res_ppi, 11).est
    erpt_cpi = erpt_at(res_cpi, 11).est

    y_d1, X_d1 = build_design(panel_diff, panel_diff["d_ln_IPI"] - panel_diff["d_ln_PPI"], k=11)
    y_d2, X_d2 = build_design(panel_diff, panel_diff["d_ln_PPI"] - panel_diff["d_ln_CPI"], k=11)

    res_d1 = fit_hac_ols(y_d1, X_d1, maxlags=12)
    res_d2 = fit_hac_ols(y_d2, X_d2, maxlags=12)

    delta_1 = erpt_at(res_d1, 11).est
    delta_2 = erpt_at(res_d2, 11).est

    assert abs(delta_1 - (erpt_ipi - erpt_ppi)) < 1e-10
    assert abs(delta_2 - (erpt_ppi - erpt_cpi)) < 1e-10


def test_linear_combination_se_matches_manual_c_sigma_c(panel_diff):
    """선형결합 SE가 직접 계산한 sqrt(c'Σc) 및 statsmodels t_test SE와 일치한다."""
    y, X = build_design(panel_diff, "d_ln_IPI", k=11)
    res = fit_hac_ols(y, X, maxlags=12)
    names = list(res.params.index)
    sigma = res.cov_params().to_numpy(dtype=float)

    # 1) ERPT(11) = Σ_{i=0}^{11} β_i
    lc_11 = erpt_at(res, 11)
    c_11 = np.array([1.0 if nm.startswith("er_L") else 0.0 for nm in names], dtype=float)
    manual_se_11 = float(np.sqrt(c_11 @ sigma @ c_11))
    sm_se_11 = float(np.asarray(res.t_test(c_11).sd).squeeze())
    assert abs(lc_11.se - manual_se_11) < 1e-12
    assert abs(lc_11.se - sm_se_11) < 1e-10

    # 2) H2 지연 누적 S = Σ_{i=1}^{11} β_i 및 1 - β_0
    weights_s = {f"er_L{i}": 1.0 for i in range(1, 12)}
    lc_s = linear_combination(res, weights_s)
    c_s = np.array([weights_s.get(nm, 0.0) for nm in names], dtype=float)
    manual_se_s = float(np.sqrt(c_s @ sigma @ c_s))
    assert abs(lc_s.se - manual_se_s) < 1e-12

    lc_one_minus_b0 = linear_combination(res, {"er_L0": -1.0}, offset=1.0)
    assert abs(lc_one_minus_b0.est - (1.0 - float(res.params["er_L0"]))) < 1e-12
    assert abs(lc_one_minus_b0.se - float(res.bse["er_L0"])) < 1e-12


def test_one_sided_pvalue_direction():
    """단측 p값의 방향: 가설 성립 방향일 때 작은 p값을 반환한다."""
    # H1/H2 (대립가설 > 0): 양수 추정치가 작은 p, 음수 추정치가 큰 p
    p_pos_gt = one_sided_pvalue(2.0, 1.0, direction="greater")
    p_neg_gt = one_sided_pvalue(-2.0, 1.0, direction="greater")
    assert p_pos_gt < 0.05
    assert p_neg_gt > 0.95
    assert abs(p_pos_gt + p_neg_gt - 1.0) < 1e-12

    # H3 (대립가설 < 0): 음수 추정치가 작은 p, 양수 추정치가 큰 p
    p_neg_lt = one_sided_pvalue(-2.0, 1.0, direction="less")
    p_pos_lt = one_sided_pvalue(2.0, 1.0, direction="less")
    assert p_neg_lt < 0.05
    assert p_pos_lt > 0.95
    assert abs(p_neg_lt - p_pos_gt) < 1e-12


def test_ar2_cumulative_irf_h0_matches_beta0_and_delta_se(panel_diff):
    """AR(2) 누적 IRF의 h=0 값·SE가 β_0와 일치하고, h=11 SE가 수치미분과 일치한다."""
    for col in ("d_ln_IPI", "d_ln_PPI", "d_ln_CPI"):
        y, X = build_design(panel_diff, col, k=11, ar_lags=2)
        assert len(y) == 300
        res = fit_hac_ols(y, X, maxlags=12)

        irf0 = ar_cumulative_irf(res, h=0, k=11, ar_lags=2)
        assert abs(irf0.est - float(res.params["er_L0"])) < 1e-12
        assert abs(irf0.se - float(res.bse["er_L0"])) < 1e-12

        # h=11 해석적 delta method SE 대 중앙차분 수치미분 SE 대조
        irf11 = ar_cumulative_irf(res, h=11, k=11, ar_lags=2)
        theta = res.params.to_numpy(dtype=float)
        names = list(res.params.index)
        sigma = res.cov_params().to_numpy(dtype=float)
        eps = 1e-7
        num_grad = np.zeros_like(theta)
        for idx in range(len(theta)):
            t_plus = theta.copy()
            t_minus = theta.copy()
            t_plus[idx] += eps
            t_minus[idx] -= eps
            f_plus, _ = _eval_ar_cum_irf_from_theta(
                t_plus, names, h=11, k=11, start_lag=0, ar_lags=2
            )
            f_minus, _ = _eval_ar_cum_irf_from_theta(
                t_minus, names, h=11, k=11, start_lag=0, ar_lags=2
            )
            num_grad[idx] = (f_plus - f_minus) / (2.0 * eps)
        num_se = float(np.sqrt(num_grad @ sigma @ num_grad))
        assert abs(irf11.se - num_se) < 1e-8


def test_interaction_excludes_monthly_dummies(panel_diff):
    """H3 교차항 사양: 상수·환율·유가·산출갭만 D_t와 교차하고 월 더미 11개는 교차하지 않는다."""
    y, X = build_design(panel_diff, "d_ln_CPI", k=11, start_lag=0, interact_from="2016-01")
    assert len(y) == 300
    # 비계절 19개 + D 교차 19개 + 월더미 11개 = 49개
    assert X.shape[1] == 49
    assert "D" in X.columns
    assert all(f"D_er_L{i}" in X.columns for i in range(12))
    assert all(f"D_oil_L{i}" in X.columns for i in range(5))
    assert "D_gap_L1" in X.columns
    assert not any(col.startswith("D_M_") for col in X.columns)
    assert float(X.loc["2015-12", "D"]) == 0.0
    assert float(X.loc["2016-01", "D"]) == 1.0

