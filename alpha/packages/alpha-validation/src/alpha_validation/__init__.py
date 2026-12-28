"""Project ALPHA validation gauntlet (spec §8): walk-forward, randomized-price null, bootstrap CIs.

Engine-agnostic statistical primitives consumed by the ``alpha validate`` CLI. They operate on
return/equity arrays and an injected strategy callable, so this package depends only on
``alpha_core`` (the architecture DAG).
"""

from __future__ import annotations

from importlib.metadata import version

from alpha_validation.bar_permutation import OHLC, permute_bars, permute_bars_multi
from alpha_validation.barrier import (
    BarrierCounts,
    BarrierResult,
    Outcome,
    aggregate_outcomes,
    barrier_outcome,
    excursion_quantiles,
)
from alpha_validation.bootstrap import (
    ConfidenceInterval,
    Statistic,
    block_bootstrap_ci,
    risk_of_ruin,
    stationary_bootstrap_indices,
)
from alpha_validation.conditional import (
    LiftResult,
    apply_fdr,
    conditional_lift,
    lift_table,
    monotonic_trend,
    two_proportion_pvalue,
)
from alpha_validation.cpcv import (
    CPCVSplit,
    combinatorial_purged_splits,
    n_cpcv_splits,
)
from alpha_validation.dsr import (
    DeflatedSharpeResult,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)
from alpha_validation.forecast_calibration import (
    ForecastCalibratedOriginEvaluationV1,
    ForecastCalibrationContractV1,
    ForecastCalibrationFitV1,
    ForecastCalibrationMetricsV1,
    ForecastCalibrationOriginV1,
    ForecastStateDiagnosticV1,
    KronosCalibratedAssessmentV1,
    assess_kronos_calibrated_candidate,
    evaluate_frozen_calibration,
    fit_rolling_conformal_blend,
)
from alpha_validation.forecast_eval import (
    ForecastEvalSummary,
    OriginScore,
    bootstrap_end_returns,
    central_coverage,
    crps_sample,
    pinball_loss,
    rw_drift_end_returns,
    score_origin,
    summarize_scores,
)
from alpha_validation.mcpt import MultiScoreFn, ScoreFn, permutation_test, permutation_test_multi
from alpha_validation.metrics import (
    DrawdownEpisode,
    FloatArray,
    FloatSeq,
    annualized_volatility,
    cagr,
    drawdown_episodes,
    expected_shortfall,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    to_returns,
    value_at_risk,
)
from alpha_validation.montecarlo import (
    NullResult,
    StrategyFn,
    garch_paths,
    parametric_price_null,
    randomized_price_null,
    student_t_paths,
)
from alpha_validation.overfitting import PBOResult, probability_of_backtest_overfitting
from alpha_validation.path_montecarlo import (
    MonteCarloFamilySummaryV1,
    MonteCarloReviewV1,
    PathMetricArrays,
    RegimePathResult,
    empirical_return_paths,
    path_metric_arrays,
    regime_switching_return_paths,
    student_t_return_paths,
    summarize_path_family,
)
from alpha_validation.propfirm import (
    FIRM_PRESETS,
    PropFirmResult,
    PropFirmRules,
    simulate_propfirm,
)
from alpha_validation.proportion import (
    MultipleTestResult,
    ProportionInterval,
    autocorrelation_effective_size,
    benjamini_hochberg,
    newcombe_diff_interval,
    wilson_interval,
)
from alpha_validation.reality_check import DataSnoopingResult, reality_check, spa_test
from alpha_validation.trade_dependence import RunsTestResult, runs_test, trade_runs_test
from alpha_validation.verdict import VerdictSummary, grade_tail_risk, grade_verdict
from alpha_validation.walkforward import Split, walk_forward_splits

__version__ = version("alpha-validation")

__all__ = [
    "BarrierCounts",
    "BarrierResult",
    "CPCVSplit",
    "ConfidenceInterval",
    "DataSnoopingResult",
    "DeflatedSharpeResult",
    "FIRM_PRESETS",
    "DrawdownEpisode",
    "FloatArray",
    "FloatSeq",
    "ForecastEvalSummary",
    "ForecastCalibratedOriginEvaluationV1",
    "ForecastCalibrationContractV1",
    "ForecastCalibrationFitV1",
    "ForecastCalibrationMetricsV1",
    "ForecastCalibrationOriginV1",
    "ForecastStateDiagnosticV1",
    "LiftResult",
    "MultiScoreFn",
    "MultipleTestResult",
    "MonteCarloFamilySummaryV1",
    "MonteCarloReviewV1",
    "OHLC",
    "PathMetricArrays",
    "NullResult",
    "OriginScore",
    "KronosCalibratedAssessmentV1",
    "Outcome",
    "PBOResult",
    "PropFirmResult",
    "PropFirmRules",
    "ProportionInterval",
    "RegimePathResult",
    "RunsTestResult",
    "ScoreFn",
    "Split",
    "Statistic",
    "StrategyFn",
    "VerdictSummary",
    "__version__",
    "aggregate_outcomes",
    "annualized_volatility",
    "apply_fdr",
    "assess_kronos_calibrated_candidate",
    "autocorrelation_effective_size",
    "barrier_outcome",
    "benjamini_hochberg",
    "block_bootstrap_ci",
    "bootstrap_end_returns",
    "cagr",
    "central_coverage",
    "combinatorial_purged_splits",
    "conditional_lift",
    "crps_sample",
    "deflated_sharpe",
    "empirical_return_paths",
    "excursion_quantiles",
    "expected_max_sharpe",
    "expected_shortfall",
    "evaluate_frozen_calibration",
    "fit_rolling_conformal_blend",
    "garch_paths",
    "grade_verdict",
    "grade_tail_risk",
    "drawdown_episodes",
    "lift_table",
    "max_drawdown",
    "monotonic_trend",
    "n_cpcv_splits",
    "newcombe_diff_interval",
    "path_metric_arrays",
    "parametric_price_null",
    "permutation_test",
    "permutation_test_multi",
    "permute_bars",
    "permute_bars_multi",
    "pinball_loss",
    "probabilistic_sharpe_ratio",
    "probability_of_backtest_overfitting",
    "profit_factor",
    "randomized_price_null",
    "regime_switching_return_paths",
    "student_t_return_paths",
    "reality_check",
    "runs_test",
    "risk_of_ruin",
    "rw_drift_end_returns",
    "score_origin",
    "sharpe_ratio",
    "simulate_propfirm",
    "spa_test",
    "stationary_bootstrap_indices",
    "student_t_paths",
    "summarize_path_family",
    "summarize_scores",
    "to_returns",
    "trade_runs_test",
    "two_proportion_pvalue",
    "value_at_risk",
    "walk_forward_splits",
    "wilson_interval",
]
