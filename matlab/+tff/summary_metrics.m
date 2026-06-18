function s = summary_metrics(quantiles, actuals, levels)
%SUMMARY_METRICS Headline metrics for one forecast group.
%
%   s = TFF.SUMMARY_METRICS(quantiles, actuals, levels) returns a struct with:
%       wql             CRPS-like aggregate = 2 * mean pinball loss over levels
%       wql_normalized  wql divided by mean |actual| (scale-free)
%       pce             Probabilistic Calibration Error (see TFF.PCE)
%       cce             Centered Calibration Error (see TFF.CCE)
%       median_mae      mean absolute error of the median forecast
%       n_obs           number of (non-NaN) evaluated observations
%
%   This mirrors timesfm_forecasting.metrics.summary.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    pin = tff.pinball_by_level(quantiles, actuals, levels);
    actuals = double(actuals);
    mask = ~isnan(actuals);
    [n, ~, H] = size(quantiles);

    % Python: median_idx = len(levels)//2 (0-based) -> +1 for MATLAB indexing.
    medianIdx = floor(numel(levels) / 2) + 1;
    med = double(reshape(quantiles(:, medianIdx, :), [n, H]));
    ae = abs(actuals - med);
    mae = mean(ae(mask));
    scale = mean(abs(actuals(mask))) + 1e-8;
    meanPin = mean(pin.pinball);

    s = struct();
    s.wql = 2.0 * meanPin;
    s.wql_normalized = 2.0 * meanPin / scale;
    s.pce = tff.pce(quantiles, actuals, levels);
    s.cce = tff.cce(quantiles, actuals, levels);
    s.median_mae = mae;
    s.n_obs = sum(mask(:));
end
