function o=gdnmf_v18_config(X,K,profile)
%GDNMF_V18_CONFIG Observed-column preview and bilateral residual projections.
% joint   observed preview plus first-step response of both transforms
% fast    observed preview alone
% coupled response without a preview
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','fast','coupled'})),'Unknown V18 profile.');
o=gdnmf_v17_config(X,K);
o.predict_code=false; o.predict_chains=false;
o.observed_preview=~strcmp(profile,'coupled');
o.response_gain=6*double(~strcmp(profile,'fast'));
end
