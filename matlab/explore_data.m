%% 01 - Explore the dataset
% MATLAB port of notebooks/01_explore_data.ipynb.
%
% Loads the grouped time-series collection built by scripts/01_build_dataset.py
% and shows the groupings (domain -> dataset -> frequency, plus the hierarchical
% group) and some example series.
%
% Run this from the matlab/ folder (so the +tff package is on the path), e.g.
%   >> cd matlab
%   >> explore_data
% Build the dataset first if data/raw/series.h5 does not exist yet.

cfg = tff.config();
fprintf('raw file     : %s\n', cfg.raw_file);
fprintf('forecast file: %s\n', cfg.forecast_file);

%% Grouping structure
% metadata.csv is the index for slicing the data. Each series belongs to a
% domain (coarse), a dataset (mid), and a group_id = dataset__freq (fine).

metaFile = fullfile(fileparts(cfg.raw_file), 'metadata.csv');
meta = readtable(metaFile, 'TextType', 'string');
fprintf('total series: %d\n', height(meta));

counts = groupsummary(meta, {'domain', 'dataset', 'freq'});
counts.Properties.VariableNames{'GroupCount'} = 'n_series';
disp(counts);

%% Series length distribution
% Most series are long (>= 1000 observations).

figure;
histogram(meta.n_obs, 40);
hold on;
xline(1000, 'r--', '1000 obs');
xlabel('series length (observations)');
ylabel('count');
title('Series length distribution');

%% Example series, one per group
% The raw HDF5 stores each group as an [n, L] matrix (NaN-padded) plus a length
% vector.

raw = tff.load_raw(cfg.raw_file);
G = numel(raw.groups);
figure('Position', [100, 100, 900, 180 * G]);
for i = 1:G
    g = raw.groups(i);
    series = g.target(1, 1:g.length(1));
    subplot(G, 1, i);
    plot(series, 'LineWidth', 0.7);
    title(sprintf('%s  (%s)', g.group_id, g.attrs.domain), ...
        'Interpreter', 'none', 'FontSize', 9);
end

%% Hierarchical group
% hierarchical_sales encodes a nested hierarchy in its item_id; the metadata
% exposes parsed levels so the data can be grouped hierarchically.

% The hierarchical column may load as logical/numeric or as "True"/"False" text.
hcol = meta.hierarchical;
if isnumeric(hcol) || islogical(hcol)
    isH = logical(hcol);
else
    isH = (string(hcol) == "True");
end
h = meta(isH, :);
if height(h) > 0
    cols = intersect({'item_id', 'hierarchy', 'hierarchy_depth', 'n_obs'}, ...
        meta.Properties.VariableNames, 'stable');
    disp(head(h(:, cols), 10));
else
    fprintf('No hierarchical group selected in this build.\n');
end
