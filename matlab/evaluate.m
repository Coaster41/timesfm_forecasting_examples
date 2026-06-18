function evaluate(forecastFile, outDir)
%EVALUATE Compute calibration / accuracy metrics from saved forecasts.
%
%   MATLAB port of scripts/03_evaluate.py. Reads the forecast HDF5 file and
%   writes tidy CSVs under <results_dir>/metrics:
%
%       summary.csv            one row per group: wQL, PCE, CCE, MAE, ...
%       coverage_by_level.csv  reliability-diagram data per group
%       coverage_by_lead.csv   coverage vs lead time per group/level
%       pinball_by_level.csv   pinball loss per group/level
%       interval_coverage.csv  central-interval coverage per group
%
%   Usage:
%       evaluate                                   % defaults from TFF.CONFIG
%       evaluate('../data/forecasts/forecasts.h5') % explicit input file
%       evaluate(forecastFile, outDir)             % explicit input and output
%
%   Run from the matlab/ folder (so the +tff package is on the path), or add
%   this folder to the MATLAB path first: addpath('matlab').

    cfg = tff.config();
    if nargin < 1 || isempty(forecastFile)
        forecastFile = cfg.forecast_file;
    end
    if nargin < 2 || isempty(outDir)
        outDir = fullfile(cfg.results_dir, 'metrics');
    end
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    data = tff.load_forecasts(forecastFile);
    levels = data.quantile_levels;

    nG = numel(data.groups);
    summaryRows = cell(nG, 1);
    covLvl  = cell(nG, 1);
    covLead = cell(nG, 1);
    pinLvl  = cell(nG, 1);
    intCov  = cell(nG, 1);

    for i = 1:nG
        g = data.groups(i);
        gid = g.group_id;
        res = tff.evaluate_group(g, levels);
        s = res.summary;
        a = g.attrs;

        summaryRows{i} = table(string(gid), string(a.dataset), ...
            string(a.domain), string(a.freq), a.horizon, s.wql, ...
            s.wql_normalized, s.pce, s.cce, s.median_mae, s.n_obs, ...
            'VariableNames', {'group_id', 'dataset', 'domain', 'freq', ...
             'horizon', 'wql', 'wql_normalized', 'pce', 'cce', ...
             'median_mae', 'n_obs'});
        covLvl{i}  = prepend_gid(res.coverage_by_level, gid);
        covLead{i} = prepend_gid(res.coverage_by_lead, gid);
        pinLvl{i}  = prepend_gid(res.pinball_by_level, gid);
        intCov{i}  = prepend_gid(res.interval_coverage, gid);

        fprintf('  [%s] wQL=%.4f  PCE=%.4f  MAE=%.4f\n', ...
            gid, s.wql, s.pce, s.median_mae);
    end

    summaryRows = vertcat(summaryRows{:});
    writetable(summaryRows, fullfile(outDir, 'summary.csv'));
    writetable(vertcat(covLvl{:}),  fullfile(outDir, 'coverage_by_level.csv'));
    writetable(vertcat(covLead{:}), fullfile(outDir, 'coverage_by_lead.csv'));
    writetable(vertcat(pinLvl{:}),  fullfile(outDir, 'pinball_by_level.csv'));
    writetable(vertcat(intCov{:}),  fullfile(outDir, 'interval_coverage.csv'));

    fprintf('\nWrote metric CSVs to %s\n', outDir);
    fprintf('\nMacro-average across groups:\n');
    fprintf('  wql         %.6f\n', mean(summaryRows.wql));
    fprintf('  pce         %.6f\n', mean(summaryRows.pce));
    fprintf('  median_mae  %.6f\n', mean(summaryRows.median_mae));
end

function T = prepend_gid(T, gid)
    col = repmat(string(gid), height(T), 1);
    T = addvars(T, col, 'Before', 1, 'NewVariableNames', 'group_id');
end
