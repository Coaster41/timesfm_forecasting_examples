% load_example.m
% -------------------------------------------------------------------------
% Minimal example of reading the pipeline's HDF5 outputs in MATLAB.
%
% The forecast file (data/forecasts/forecasts.h5) stores one HDF5 group per
% (dataset, freq) group. Each group holds fixed-shape numeric arrays, so they
% are read directly with h5read -- no toolboxes required.
%
% NOTE on array orientation: HDF5 is row-major, MATLAB is column-major, so
% h5read returns arrays with the dimensions reversed relative to Python. For a
% Python array of shape [n, Q, H], h5read returns size [H, Q, n].
% -------------------------------------------------------------------------

forecast_file = fullfile('..', 'data', 'forecasts', 'forecasts.h5');

info = h5info(forecast_file);
group_names = {info.Groups.Name};       % e.g. '/electricity__H'
fprintf('Groups in %s:\n', forecast_file);
disp(group_names');

quantile_levels = h5read(forecast_file, '/quantile_levels');   % [Q x 1]

% --- pick a group and read its arrays ------------------------------------
gid = '/electricity__H';

series_id = h5read(forecast_file, [gid '/series_id']);   % [n x 1]
actuals   = h5read(forecast_file, [gid '/actuals']);     % [H x n]  (ground truth)
point     = h5read(forecast_file, [gid '/point']);       % [H x n]  (point forecast)
quantiles = h5read(forecast_file, [gid '/quantiles']);   % [H x Q x n]
lead_time = h5read(forecast_file, [gid '/lead_time']);   % [H x 1]

horizon = double(h5readatt(forecast_file, gid, 'horizon'));
fprintf('\n%s: %d series, horizon=%d, %d quantile levels\n', ...
        gid, numel(series_id), horizon, numel(quantile_levels));

% --- plot the forecast fan for the first series --------------------------
row    = 1;
q_row  = squeeze(quantiles(:, :, row));   % [H x Q]
median_idx = ceil(numel(quantile_levels) / 2);

figure; hold on;
% 10-90 / 20-80 / 30-70 quantile bands
for k = 1:(median_idx - 1)
    lo = q_row(:, k);
    hi = q_row(:, end - k + 1);
    fill([lead_time; flipud(lead_time)], [lo; flipud(hi)], [0 0.4 0.8], ...
         'FaceAlpha', 0.12, 'EdgeColor', 'none');
end
plot(lead_time, q_row(:, median_idx), 'b-', 'LineWidth', 1.2);   % median
plot(lead_time, actuals(:, row),      'k-', 'LineWidth', 1.2);   % actual
xlabel('lead time (T+h)'); ylabel('value');
title(sprintf('%s  series\\_id=%d', gid(2:end), series_id(row)), ...
      'Interpreter', 'tex');
legend({'quantile bands', '', '', '', 'median forecast', 'actual'}, ...
       'Location', 'best');

% --- raw series live in data/raw/series.h5 with the same convention -------
% target = h5read('../data/raw/series.h5', '/electricity__H/target');  % [L x n]
% length = h5read('../data/raw/series.h5', '/electricity__H/length');  % [n x 1]
% metadata (groupings) is in data/raw/metadata.csv -> readtable(...)
