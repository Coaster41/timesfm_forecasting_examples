function cfg = config(varargin)
%CONFIG Resolve pipeline file paths (MATLAB port of timesfm_forecasting.config).
%
%   cfg = TFF.CONFIG() returns a struct of absolute paths matching the defaults
%   in config/default.yaml, resolved relative to the repository root:
%       cfg.repo_root      repo root directory
%       cfg.raw_file       data/raw/series.h5
%       cfg.forecast_file  data/forecasts/forecasts.h5
%       cfg.results_dir    results
%
%   cfg = TFF.CONFIG('forecast_file', 'data/forecasts/forecasts_grouped_long.h5')
%   overrides individual fields. Relative paths are resolved from the repo root;
%   absolute paths are used as-is.
%
%   Unlike the Python config there is no YAML parsing here: the quantile levels
%   and per-group attributes are read back from the HDF5 file itself (see
%   TFF.LOAD_FORECASTS), so only the file paths need resolving.

    here = fileparts(mfilename('fullpath'));   % matlab/+tff
    root = fileparts(fileparts(here));         % repo root (two levels up)

    cfg = struct();
    cfg.repo_root     = root;
    cfg.raw_file      = fullfile(root, 'data', 'raw', 'series.h5');
    cfg.forecast_file = fullfile(root, 'data', 'forecasts', 'forecasts.h5');
    cfg.results_dir   = fullfile(root, 'results');

    for k = 1:2:numel(varargin)
        name = varargin{k};
        if ~isfield(cfg, name)
            error('tff:config:unknownField', 'Unknown config field "%s".', name);
        end
        cfg.(name) = resolve(varargin{k + 1}, root);
    end
end

function p = resolve(p, root)
    p = char(p);
    isAbsolute = ~isempty(p) && (p(1) == '/' || ...
        (ispc && numel(p) >= 2 && p(2) == ':'));
    if ~isAbsolute
        p = fullfile(root, p);
    end
end
