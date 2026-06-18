function val = pce(quantiles, actuals, levels)
%PCE Probabilistic Calibration Error.
%
%   val = TFF.PCE(quantiles, actuals, levels) returns the mean absolute gap
%   between nominal and empirical coverage across all quantile levels:
%
%       PCE = (1/|Q|) * sum_q |q - empirical_coverage(q)|
%
%   Bounded in [0, 0.5]; lower is better-calibrated.

    cov = tff.coverage_by_level(quantiles, actuals, levels);
    val = mean(abs(cov.gap));
end
