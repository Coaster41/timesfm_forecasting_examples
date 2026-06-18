function loss = pinball(y, pred, q)
%PINBALL Element-wise pinball (quantile) loss for level q.
%
%   loss = TFF.PINBALL(y, pred, q) returns max(q*(y-pred), (q-1)*(y-pred)),
%   the proper scoring rule for a single quantile level q in (0, 1). y and pred
%   are arrays of matching size; loss has the same size.

    d = y - pred;
    loss = max(q .* d, (q - 1.0) .* d);
end
