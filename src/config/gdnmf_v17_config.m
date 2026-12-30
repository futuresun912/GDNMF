function o=gdnmf_v17_config(X,K,profile)
%GDNMF_V17_CONFIG Feed a virtual supervised code into both transform gradients.
% 'joint'   H predictor followed by the V16 chain predictor.
% 'oneway'  H predictor only, without feedback to H in the first sweep.
% 'control' same filter and centering, without the H predictor.
% 'raw'     both predictors without observation centering.
% 'refresh' two predictors with a fresh local kernel for each proposal.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','oneway','control','raw','refresh'})),'Unknown V17 profile.');
o=gdnmf_v16_config(X,K);
o.center_observed=~strcmp(profile,'raw');
o.predict_code=~strcmp(profile,'control');
o.predict_chains=~strcmp(profile,'oneway');
% Reuse one local kernel only where it fits within the 4096 column cap.
% The kernel is local to this fit and does not enter pretraining.
if strcmp(o.filter_view,'residual') && size(X,2)<=4096 && ~strcmp(profile,'refresh')
    o.stationary=true;
end
end
