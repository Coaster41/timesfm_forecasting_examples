function raw = load_raw(path)
%LOAD_RAW Read series.h5 into a struct (MATLAB port of storage.load_raw).
%
%   raw = TFF.LOAD_RAW() reads the default raw file from TFF.CONFIG.
%   raw = TFF.LOAD_RAW(path) reads a specific file.
%
%   Returns a struct with fields:
%     group_ids : cell array of group names (without the leading '/')
%     groups    : struct array, one element per group, with fields
%                   group_id  char
%                   target    [n x L]   full series, NaN-padded on the RIGHT
%                   length    [n x 1]    true length of each series
%                   series_id [n x 1]    global series ids
%                   item_id   cell of char (original ids)
%                   attrs     struct (dataset/domain/freq/horizon/hierarchical)
%
%   As in TFF.LOAD_FORECASTS, arrays are permuted back to the Python layout
%   (target is [n, L], not the [L, n] that h5read returns).

    if nargin < 1 || isempty(path)
        cfg = tff.config();
        path = cfg.raw_file;
    end
    if exist(path, 'file') ~= 2
        error('tff:load_raw:missingFile', 'Raw file not found: %s', path);
    end

    info = h5info(path);
    gids = cell(1, numel(info.Groups));
    for i = 1:numel(info.Groups)
        name = info.Groups(i).Name;
        gids{i} = name(2:end);
    end

    groups = struct([]);
    for i = 1:numel(gids)
        base = ['/' gids{i}];
        g = struct();
        g.group_id  = gids{i};
        g.target    = double(h5read(path, [base '/target'])');   % [L,n]->[n,L]
        g.length    = double(h5read(path, [base '/length']));    % [n x 1]
        g.series_id = double(h5read(path, [base '/series_id'])); % [n x 1]
        item        = h5read(path, [base '/item_id']);           % cellstr / string
        g.item_id   = cellstr(item);
        g.attrs     = read_attrs(path, base);
        groups(i) = g; %#ok<AGROW>
    end

    raw = struct();
    raw.group_ids = gids;
    raw.groups = groups;
end

function attrs = read_attrs(path, groupPath)
    attrs = struct();
    names = {'dataset', 'domain', 'freq', 'horizon', 'hierarchical'};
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
            % attribute absent
        end
    end
end
