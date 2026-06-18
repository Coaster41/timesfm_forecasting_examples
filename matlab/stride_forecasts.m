%% 03 - Strided (rolling-origin) forecasts
% MATLAB port of notebooks/03_stride_forecasts.ipynb.
%
% scripts/02_run_forecasts.py can forecast at a fixed STRIDE instead of one
% random window per series: with forecast.stride = s it makes a forecast every s
% steps along each series (a rolling origin). A series then contributes several
% rows, one per cutoff, sharing series_id and distinguished by cutoff_offset.
% forecast.max_forecasts_per_group caps the total per group and
% forecast.save_horizons keeps only a chosen (possibly sparse) set of lead times.
%
% Run from the matlab/ folder (so the +tff package is on the path):
%   >> cd matlab
%   >> stride_forecasts                                  % default forecast file
%   >> stride_forecasts('../data/forecasts/forecasts.h5')% a specific strided run

function stride_forecasts(forecastFile)
    cfg = tff.config();
    if nargin < 1 || isempty(forecastFile)
        forecastFile = cfg.forecast_file;
    end

    data = tff.load_forecasts(forecastFile);
    levels = data.quantile_levels;
    groups = data.groups;
    fprintf('forecast file: %s\n', forecastFile);
    fprintf('groups: %s\n', strjoin(data.group_ids, ', '));

    %% How many windows did each group get?
    % stride attribute, rows, distinct series, max windows/series, stored leads.
    fprintf('\n%-20s %7s %7s %9s %11s %9s\n', 'group_id', 'stride', 'n_rows', ...
        'n_series', 'max_win/s', 'n_lead');
    for i = 1:numel(groups)
        g = groups(i);
        [~, ~, ic] = unique(g.series_id);
        counts = accumarray(ic, 1);
        if isfield(g.attrs, 'stride'), s = g.attrs.stride; else, s = 0; end
        fprintf('%-20s %7d %7d %9d %11d %9d\n', g.group_id, s, ...
            numel(g.series_id), numel(counts), max(counts), numel(g.lead_time));
    end

    %% Rolling-origin forecasts for the busiest series
    % Pick the (group, series) with the most rolling windows and place every
    % forecast on a shared timeline: t = 0 is the natural series end, and a
    % window made at cutoff_offset = o lands at t = -o + lead_time.
    [bg, bs, bn] = pick_busiest(groups);
    fprintf('\nbusiest: %s series_id=%d with %d windows\n', ...
        groups(bg).group_id, bs, bn);
    if bn > 1
        plot_rolling(groups(bg), levels, bs, 12);
    else
        fprintf(['Only one window per series in this file -- rerun stage 2 ' ...
            'with forecast.stride > 0 to see rolling forecasts.\n']);
    end

    %% Stride spacing & sparse lead times
    g = groups(bg);
    offs = sort(unique(g.cutoff_offset(g.series_id == bs)));
    fprintf('\n%s series %d: %d cutoffs, offset spacing (first 10): %s\n', ...
        g.group_id, bs, numel(offs), mat2str(diff(offs(1:min(11, end)))'));

    figure;
    subplot(1, 2, 1);
    plot(offs, 'o-', 'MarkerSize', 3);
    title('cutoff\_offset per window');
    xlabel('window #'); ylabel('cutoff\_offset (steps back)');
    subplot(1, 2, 2);
    stem(g.lead_time, ones(size(g.lead_time)));
    title(sprintf('stored lead times (n=%d)', numel(g.lead_time)));
    xlabel('lead time (T+h)'); set(gca, 'YTick', []);
end


% ------------------------------------------------------------------------- local
function [bg, bs, bn] = pick_busiest(groups)
%PICK_BUSIEST Index of group + series id with the most rolling windows.
    bg = 1; bs = NaN; bn = 0;
    for i = 1:numel(groups)
        [u, ~, ic] = unique(groups(i).series_id);
        counts = accumarray(ic, 1);
        [m, j] = max(counts);
        if m > bn
            bn = m; bg = i; bs = double(u(j));
        end
    end
    if isnan(bs) && ~isempty(groups)
        bs = double(groups(bg).series_id(1));
    end
end

function plot_rolling(g, levels, sid, maxWindows)
%PLOT_ROLLING Overlay the rolling forecast fans for one series.
    if nargin < 4, maxWindows = 12; end
    rows = find(g.series_id == sid);
    % earliest cutoff (largest offset) first -> left-to-right in time
    [~, ord] = sort(g.cutoff_offset(rows), 'descend');
    rows = rows(ord);
    if numel(rows) > maxWindows
        idx = round(linspace(1, numel(rows), maxWindows));
        rows = rows(idx);
    end
    lead = g.lead_time(:)';
    medIdx = floor(numel(levels) / 2) + 1;

    figure; hold on;
    % historical context of the earliest window as a faint reference line
    r0 = rows(1);
    ctx = g.context(r0, :); ctx = ctx(~isnan(ctx));
    off0 = double(g.cutoff_offset(r0));
    plot((-off0 - numel(ctx)):(-off0 - 1), ctx, 'Color', [0.6 0.6 0.6], ...
        'LineWidth', 0.6);

    cmap = parula(numel(rows));
    for k = 1:numel(rows)
        r = rows(k);
        off = double(g.cutoff_offset(r));
        x = -off + lead;
        q = squeeze(g.quantiles(r, :, :));   % [Q, H]
        lo = q(1, :); hi = q(end, :);
        fill([x, fliplr(x)], [lo, fliplr(hi)], cmap(k, :), ...
            'FaceAlpha', 0.15, 'EdgeColor', 'none');
        plot(x, q(medIdx, :), 'Color', cmap(k, :), 'LineWidth', 1.2, ...
            'Marker', 'o', 'MarkerSize', 3);
        plot(x, g.actuals(r, :), 'k', 'LineWidth', 0.8, 'Marker', '.', ...
            'MarkerSize', 6);
        xline(-off, ':', 'Color', cmap(k, :), 'LineWidth', 0.6);
    end
    xlabel('time relative to natural series end (t=0)');
    ylabel('value');
    title(sprintf('%s  series\\_id=%d  (%d rolling windows shown)  black = actuals', ...
        g.group_id, sid, numel(rows)));
end
