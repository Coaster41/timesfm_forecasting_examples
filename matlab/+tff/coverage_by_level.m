function T = coverage_by_level(quantiles, actuals, levels)
%COVERAGE_BY_LEVEL Empirical coverage per quantile level.
%
%   T = TFF.COVERAGE_BY_LEVEL(quantiles, actuals, levels) returns a table with
%   columns level, coverage, gap. Coverage at level q is the fraction of actuals
%   that fall at/below the predicted q-quantile, aggregated over all series and
%   lead times. A well-calibrated model has coverage ~= q (gap ~= 0). NaN actuals
%   are masked out.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    actuals = double(actuals);
    mask = ~isnan(actuals);
    denom = sum(mask(:));
    [n, ~, H] = size(quantiles);
    Q = numel(levels);

    level = zeros(Q, 1);
    coverage = zeros(Q, 1);
    gap = zeros(Q, 1);
    for qi = 1:Q
        pred = double(reshape(quantiles(:, qi, :), [n, H]));
        below = (actuals <= pred) & mask;
        cov = sum(below(:)) / denom;
        level(qi) = levels(qi);
        coverage(qi) = cov;
        gap(qi) = cov - levels(qi);
    end
    T = table(level, coverage, gap);
end
