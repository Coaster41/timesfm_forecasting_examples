function val = cce(quantiles, actuals, levels)
%CCE Centered Calibration Error.
%
%   val = TFF.CCE(quantiles, actuals, levels) returns the mean signed gap of the
%   central prediction intervals:
%
%       CCE = (1/|S|) * sum_s (s - empirical_interval_coverage(s))
%
%   Positive -> overconfident (intervals too narrow; under-cover);
%   negative -> underconfident (intervals too wide; over-cover). Returns NaN if
%   no symmetric interval can be formed from the available levels.

    ic = tff.interval_coverage(quantiles, actuals, levels);
    if height(ic) == 0
        val = NaN;
        return
    end
    val = mean(ic.nominal - ic.coverage);
end
