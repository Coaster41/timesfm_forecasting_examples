function data = load_forecasts(path)
%LOAD_FORECASTS Read forecasts.h5 into a struct (port of storage.load_forecasts).
%
%   data = TFF.LOAD_FORECASTS() reads the default forecast file from TFF.CONFIG.
%   data = TFF.LOAD_FORECASTS(path) reads a specific file.
%
%   Returns a struct with fields:
%     quantile_levels : [Q x 1]   ascending quantile levels (median at Q//2+1)
%     group_ids       : cell array of group names (without the leading '/')
%     groups          : struct array, one element per group, with fields
%                         group_id      char
%                         series_id     [n x 1]
%                         cutoff_offset [n x 1]
%                         context       [n x C]   NaN-padded on the LEFT
%                         ctx_length    [n x 1]
%                         actuals       [n x H]
%                         point         [n x H]
%                         quantiles     [n x Q x H]
%                         lead_time     [H x 1]   stored lead times (1..horizon,
%                                                 or a sparse save_horizons subset)
%                         attrs         struct (dataset/domain/freq/horizon/stride)
%
%   With forecast.stride > 0 a series contributes several rows (rolling cutoffs)
%   sharing series_id and distinguished by cutoff_offset. H is the number of
%   STORED lead times (== numel(lead_time)), which may be a sparse subset.
%
%   HDF5 is row-major and MATLAB is column-major, so h5read returns arrays with
%   reversed dimensions (a Python [n, Q, H] array comes back as [H, Q, n]). This
%   loader permutes everything back to the Python layout so the metric code can
%   be a direct port.

    if nargin < 1 || isempty(path)
        cfg = tff.config();
        path = cfg.forecast_file;
    end
    if exist(path, 'file') ~= 2
        error('tff:load_forecasts:missingFile', ...
            'Forecast file not found: %s', path);
    end

    data = struct();
    data.quantile_levels = double(h5read(path, '/quantile_levels'));   % [Q x 1]

    info = h5info(path);
    gids = cell(1, numel(info.Groups));
    for i = 1:numel(info.Groups)
        name = info.Groups(i).Name;     % '/electricity__H'
        gids{i} = name(2:end);
    end
    data.group_ids = gids;

    groups = struct([]);
    for i = 1:numel(gids)
        base = ['/' gids{i}];
        g = struct();
        g.group_id      = gids{i};
        g.series_id     = double(h5read(path, [base '/series_id']));    % [n x 1]
        g.cutoff_offset = read_optional(path, [base '/cutoff_offset']);
        g.ctx_length    = double(h5read(path, [base '/ctx_length']));   % [n x 1]
        g.lead_time     = double(h5read(path, [base '/lead_time']));    % [H x 1]
        g.context       = double(h5read(path, [base '/context'])');     % [C,n]->[n,C]
        g.actuals       = double(h5read(path, [base '/actuals'])');     % [H,n]->[n,H]
        g.point         = double(h5read(path, [base '/point'])');       % [H,n]->[n,H]
        q               = double(h5read(path, [base '/quantiles']));    % [H,Q,n]
        g.quantiles     = permute(q, [3 2 1]);                          % -> [n,Q,H]
        g.attrs         = read_attrs(path, base);
        groups(i) = g; %#ok<AGROW>  % first iteration grows from struct([])
    end
    data.groups = groups;
end

function v = read_optional(path, dsetPath)
    try
        v = double(h5read(path, dsetPath));
    catch
        v = [];
    end
end

function attrs = read_attrs(path, groupPath)
    attrs = struct();
    names = {'dataset', 'domain', 'freq', 'horizon', 'stride'};
    for j = 1:numel(names)
        try
            v = h5readatt(path, groupPath, names{j});
            if iscell(v)
                v = char(v{1});
            elseif ischar(v) || isstring(v)
                v = char(v);
            else
                v = double(v);
            end
            attrs.(names{j}) = v;
        catch
            % attribute absent -- leave it off the struct
        end
    end
end
