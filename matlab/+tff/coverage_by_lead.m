function T = coverage_by_lead(quantiles, actuals, levels, lead_time)
%COVERAGE_BY_LEAD Empirical coverage per (level, lead time).
%
%   T = TFF.COVERAGE_BY_LEAD(quantiles, actuals, levels) returns a table with
%   columns level, lead_time, coverage. Like TFF.COVERAGE_BY_LEVEL but resolved
%   per forecast horizon step so coverage can be tracked as the forecast reaches
%   further into the future. NaN actuals are masked out.
%
%   T = TFF.COVERAGE_BY_LEAD(..., lead_time) labels the H columns with the given
%   lead-time vector (pass a group's stored lead_time so a sparse save_horizons
%   grid reports true lead values instead of positional 1..H). Defaults to 1..H.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    actuals = double(actuals);
    mask = ~isnan(actuals);
    [n, ~, H] = size(quantiles);
    Q = numel(levels);
    if nargin < 4 || isempty(lead_time)
        lead_time_vals = (1:H)';
    else
        lead_time_vals = double(lead_time(:));
    end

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
            lead_time(r) = lead_time_vals(h);
            coverage(r) = cov;
        end
    end
    T = table(level, lead_time, coverage);
end
