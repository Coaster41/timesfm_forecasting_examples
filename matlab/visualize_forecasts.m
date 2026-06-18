%% 02 - Visualize forecasts & calibration
% MATLAB port of notebooks/02_visualize_forecasts.ipynb.
%
% Loads the TimesFM 2.5 quantile forecasts from scripts/02_run_forecasts.py and
% shows forecast fans against the held-out actuals, plus calibration diagnostics
% (reliability diagram, coverage vs lead time, per-group summary).
%
% Run from the matlab/ folder (so the +tff package is on the path):
%   >> cd matlab
%   >> visualize_forecasts

cfg = tff.config();
data = tff.load_forecasts(cfg.forecast_file);
levels = data.quantile_levels;
groups = data.groups;
fprintf('quantile levels: %s\n', mat2str(levels'));
fprintf('groups: %s\n', strjoin(data.group_ids, ', '));

%% Forecast fan for a single series
% Shows the tail of the context, the median forecast, and the 10-90 / 20-80 /
% 30-70%% quantile bands against the true future.

plot_forecast(groups(1), levels, 1, 200);

%% One example from each group
for i = 1:numel(groups)
    plot_forecast(groups(i), levels, 1, 200);
end

%% Reliability diagram (calibration)
% Empirical coverage of each predicted quantile vs its nominal level. Points on
% the diagonal = perfectly calibrated.

figure; hold on;
plot([0, 1], [0, 1], 'k--', 'LineWidth', 1);
for i = 1:numel(groups)
    g = groups(i);
    cov = tff.coverage_by_level(g.quantiles, g.actuals, levels);
    plot(cov.level, cov.coverage, '-o', 'MarkerSize', 4, ...
        'DisplayName', g.group_id);
end
xlabel('nominal quantile');
ylabel('empirical coverage');
title('Reliability diagram');
legend('Location', 'southeast', 'Interpreter', 'none', 'FontSize', 7);
axis([0 1 0 1]); axis square;

%% Coverage vs lead time
% Coverage of the central 80%% interval (levels 0.1-0.9) as the forecast reaches
% further into the future.

figure; hold on;
for i = 1:numel(groups)
    g = groups(i);
    cl = tff.coverage_by_lead(g.quantiles, g.actuals, levels);
    lo = cl(abs(cl.level - 0.1) < 1e-9, :);
    hi = cl(abs(cl.level - 0.9) < 1e-9, :);
    [~, ord] = sort(hi.lead_time);
    plot(hi.lead_time(ord), hi.coverage(ord) - lo.coverage(ord), ...
        'DisplayName', g.group_id);
end
yline(0.8, 'k--', 'nominal 0.8');
xlabel('lead time');
ylabel('central 80% interval coverage');
legend('Location', 'best', 'Interpreter', 'none', 'FontSize', 7);

%% Per-group summary metrics
rows = cell(numel(groups), 1);
for i = 1:numel(groups)
    g = groups(i);
    s = tff.summary_metrics(g.quantiles, g.actuals, levels);
    a = g.attrs;
    rows{i} = table(string(g.group_id), string(a.dataset), ...
        string(a.domain), string(a.freq), a.horizon, s.wql, ...
        s.wql_normalized, s.pce, s.cce, s.median_mae, s.n_obs, ...
        'VariableNames', {'group_id', 'dataset', 'domain', 'freq', ...
        'horizon', 'wql', 'wql_normalized', 'pce', 'cce', 'median_mae', ...
        'n_obs'});
end
summary_df = vertcat(rows{:});
disp(summary_df);


% ------------------------------------------------------------------------- local
function plot_forecast(g, levels, row, ctxTail)
%PLOT_FORECAST Forecast fan for one series (context tail + median + bands).
    if nargin < 3, row = 1; end
    if nargin < 4, ctxTail = 200; end

    ctx = g.context(row, :);
    ctx = ctx(~isnan(ctx));
    ctx = ctx(max(1, end - ctxTail + 1):end);
    actual = g.actuals(row, :);
    H = numel(actual);
    q = squeeze(g.quantiles(row, :, :));      % [Q, H]

    tCtx = (-numel(ctx):-1);
    % Use the stored lead times so a sparse save_horizons grid plots correctly.
    if isfield(g, 'lead_time') && numel(g.lead_time) == H
        tFut = g.lead_time(:)';
    else
        tFut = (1:H);
    end
    medIdx = floor(numel(levels) / 2) + 1;

    figure; hold on;
    % quantile bands: pair lowest with highest, inward
    for k = 1:(medIdx - 1)
        lo = q(k, :);
        hi = q(end - k + 1, :);
        fill([tFut, fliplr(tFut)], [lo, fliplr(hi)], [0 0.45 0.74], ...
            'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    end
    plot(tCtx, ctx, 'Color', [0.3 0.3 0.3], 'LineWidth', 0.8, ...
        'DisplayName', 'context');
    plot(tFut, actual, 'k', 'LineWidth', 1.2, 'DisplayName', 'actual');
    plot(tFut, q(medIdx, :), 'Color', [0 0.45 0.74], 'LineWidth', 1.2, ...
        'DisplayName', 'median forecast');
    xline(0, 'r:', 'LineWidth', 0.8, 'HandleVisibility', 'off');
    title(sprintf('%s  series\\_id=%d', g.group_id, g.series_id(row)));
    legend('Location', 'northwest', 'Interpreter', 'none', 'FontSize', 8);
end
