function o=gdnmf_v8_config(X,K,profile)
%GDNMF_V8_CONFIG Random factors. No spectral embedding or sample graph.
% 'joint' uses common-gradient projected updates. 'split' is the
% separate line-search experiment on the untransformed input.
% 'raw' removes the initial square-root warm-up from 'joint'.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','split','raw'})),'Unknown V8 profile.');
o=gdnmf_v6_config('fast',X,K);
o.identity_bridge=true; o.compact=true;
o.pre_iter=4; o.right_iter=4;
% Empirical rule based only on zero density. For many exact zeros
% use stronger damping and skip dynamic-range compression.
manyZeros=nnz(X)<.8*numel(X);
o.damping=.1;
if manyZeros, o.damping=3; end
o.root_warmup=strcmp(profile,'joint') && ~manyZeros;
o.balance_start=true; o.split_steps=strcmp(profile,'split');
end
