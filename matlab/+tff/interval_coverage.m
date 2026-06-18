function T = interval_coverage(quantiles, actuals, levels)
%INTERVAL_COVERAGE Coverage of central prediction intervals.
%
%   T = TFF.INTERVAL_COVERAGE(quantiles, actuals, levels) builds central
%   intervals from symmetric level pairs (e.g. 0.1 and 0.9 -> nominal 0.8) and
%   returns a table with columns nominal, coverage, gap, where coverage is the
%   fraction of actuals inside the interval. NaN actuals are masked out.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    actuals = double(actuals);
    mask = ~isnan(actuals);
    denom = sum(mask(:));
    levels = double(levels(:));
    rounded = round(levels, 6);
    [n, ~, H] = size(quantiles);

    nominal = [];
    coverage = [];
    gap = [];
    for qi = 1:numel(levels)
        ql = levels(qi);
        qu = round(1.0 - ql, 6);
        if ql >= 0.5 || ~any(abs(rounded - qu) < 1e-9)
            continue
        end
        ui = find(abs(rounded - qu) < 1e-9, 1);
        lo = double(reshape(quantiles(:, qi, :), [n, H]));
        hi = double(reshape(quantiles(:, ui, :), [n, H]));
        inside = (actuals >= lo) & (actuals <= hi) & mask;
        nom = qu - ql;
        cov = sum(inside(:)) / denom;
        nominal(end + 1, 1) = nom;        %#ok<AGROW>
        coverage(end + 1, 1) = cov;       %#ok<AGROW>
        gap(end + 1, 1) = cov - nom;      %#ok<AGROW>
    end
    T = table(nominal, coverage, gap);
end
