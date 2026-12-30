function o=gdnmf_v13_config(X,K,profile)
%GDNMF_V13_CONFIG Random pretraining and three safeguarded joint sweeps.
% 'plain' removes only the reconstruction predictor. 'direct' computes
% the same proposals with the V12 loss and softmax implementations.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','plain','direct'})),'Unknown V13 profile.');
o=gdnmf_v12_config(X,K,'code');
o.predict_radius=0;
% For sharp, uncentered cosine weights, probe a change to the direction
% of the codes on the scale of the first step. No new trainable factor.
if isfield(o,'transfer_scale') && ~strcmp(profile,'plain')
    o.predict_radius=o.step;
end
fast=~strcmp(profile,'direct');
o.stream_fit=fast;
o.stream_pretrain=fast && o.fast_products;
o.stream_transfer=fast && o.transport(1)>35;
end
