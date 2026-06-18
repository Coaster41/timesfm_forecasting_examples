function T = pinball_by_level(quantiles, actuals, levels)
%PINBALL_BY_LEVEL Mean pinball loss per quantile level.
%
%   T = TFF.PINBALL_BY_LEVEL(quantiles, actuals, levels) returns a table with
%   columns level, pinball. The pinball value is the mean over all series and
%   lead times of the per-element pinball loss at that level. NaN actuals are
%   masked out.
%
%   quantiles : [n, Q, H]   actuals : [n, H]   levels : [Q]

    actuals = double(actuals);
    mask = ~isnan(actuals);
    [n, ~, H] = size(quantiles);
    Q = numel(levels);

    level = zeros(Q, 1);
    pinballLoss = zeros(Q, 1);
    for qi = 1:Q
        pred = double(reshape(quantiles(:, qi, :), [n, H]));
        loss = tff.pinball(actuals, pred, levels(qi));
        level(qi) = levels(qi);
        pinballLoss(qi) = mean(loss(mask));
    end
    T = table(level, pinballLoss, 'VariableNames', {'level', 'pinball'});
end
