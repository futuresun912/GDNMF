function o=gdnmf_v10_config(X,K,profile)
%GDNMF_V10_CONFIG Random-start GDNMF with safeguarded decoder updates.
% Profiles share the start and alpha. 'previous' uses V9 refinement,
% 'mu' restores multiplicative W updates. 'local' omits transport of
% the supervised derivative. Use gdnmf_v9_config for the original V9.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','previous','mu','local'})),'Unknown V10 profile.');
o=gdnmf_v9_config(X,K);
% Empirical branches use only properties of X, never the target labels.
o.fast_products=size(X,2)>=size(X,1);
o.contract_start=isfield(o,'scale_warmup') && o.scale_warmup;
o.balance_start=~o.contract_start;
transfer=o.contract_start || ~o.root_warmup;
if transfer, o.alpha=100; end
if strcmp(profile,'previous'), return; end
o.local_only=strcmp(profile,'local');
o.hals=double(~strcmp(profile,'mu'));
if transfer
    o.transfer_scale=100;
    o.step=.20;
    if o.contract_start, o.step=.25; end
end
end
