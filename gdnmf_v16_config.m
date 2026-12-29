function o=gdnmf_v16_config(X,K,profile)
%GDNMF_V16_CONFIG Balanced simultaneous descent and a transform predictor.
% 'joint'  diagonal chain scaling, first-step prediction, code smoothing
% 'chain'  same chain update and prediction, without smoothing
% 'filter' only the smoothing change relative to V15
% 'parallel' omit prediction but keep scaling and smoothing
% 'stationary' reuse the first residual kernel within a single fit
% 'bounded' at most 256 reference columns in the residual filter
% Controls use identical pretraining and apply to all freeze patterns.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','chain','filter','parallel','bounded','stationary'})), ...
       'Unknown V16 profile.');
o=gdnmf_v15_config(X,K);
o.reuse_pilot=true;
o.scale_chains=~strcmp(profile,'filter');
o.predict_chains=o.scale_chains && ~strcmp(profile,'parallel');
if ~strcmp(profile,'chain')
    % Identical rule across all architectures, no dependence on labels or
    % test scores. Sharp transfer needs a local, not global, average.
    if isfield(o,'transfer_scale') || o.row_tangent
        o.filter_view='residual';
        o.filter_gain=2;
        if strcmp(profile,'stationary')
            assert(size(X,2)<=4096,'Stationary filtering is limited to 4096 samples.');
            o.stationary=true;
        end
        if strcmp(profile,'bounded'), o.filter_limit=256; end
    else
        o.filter_view='code';
        o.filter_gain=1;
    end
end
end
