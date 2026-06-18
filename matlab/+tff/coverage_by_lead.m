function T = coverage_by_lead(quantiles, actuals, levels)
%COVERAGE_BY_LEAD Empirical coverage per (level, lead time).
%
%   T = TFF.COVERAGE_BY_LEAD(quantiles, actuals, levels) returns a table with
%   columns level, lead_time, coverage. Like TFF.COVERAGE_BY_LEVEL but resolved
%   per forecast horizon step (lead_time = 1 .. H) so coverage can be tracked as
%   the forecast reaches further into the future. NaN actuals are masked out.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    actuals = double(actuals);
    mask = ~isnan(actuals);
    [n, ~, H] = size(quantiles);
    Q = numel(levels);

    nrows = Q * H;
    level = zeros(nrows, 1);
    lead_time = zeros(nrows, 1);
    coverage = zeros(nrows, 1);
    r = 0;
    for qi = 1:Q
        pred = double(reshape(quantiles(:, qi, :), [n, H]));
        below = (actuals <= pred) & mask;
        for h = 1:H
            d = sum(mask(:, h));
            if d > 0
                cov = sum(below(:, h)) / d;
            else
                cov = NaN;
            end
            r = r + 1;
            level(r) = levels(qi);
            lead_time(r) = h;
            coverage(r) = cov;
        end
    end
    T = table(level, lead_time, coverage);
end
