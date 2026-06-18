function res = evaluate_group(group, levels)
%EVALUATE_GROUP Run every metric for one loaded forecast group.
%
%   res = TFF.EVALUATE_GROUP(group, levels) takes one element of the struct
%   array returned by TFF.LOAD_FORECASTS and returns a struct with fields:
%       summary            struct from TFF.SUMMARY_METRICS
%       coverage_by_level  table
%       coverage_by_lead   table
%       pinball_by_level   table
%       interval_coverage  table
%       pce, cce           scalars
%
%   Mirrors timesfm_forecasting.metrics.evaluate_group.

    q = group.quantiles;
    a = group.actuals;
    if isfield(group, 'lead_time'), lt = group.lead_time; else, lt = []; end
    res = struct();
    res.summary           = tff.summary_metrics(q, a, levels);
    res.coverage_by_level = tff.coverage_by_level(q, a, levels);
    res.coverage_by_lead  = tff.coverage_by_lead(q, a, levels, lt);
    res.pinball_by_level  = tff.pinball_by_level(q, a, levels);
    res.interval_coverage = tff.interval_coverage(q, a, levels);
    res.pce               = tff.pce(q, a, levels);
    res.cce               = tff.cce(q, a, levels);
end
