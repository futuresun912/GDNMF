function o=gdnmf_v12_config(X,K,profile)
%GDNMF_V12_CONFIG Two-view directions for the observed-label gradient.
% 'code' disables only the deep view. 'short' stops after two sweeps.
% Neither changes the V11 initial factors, label weight or target loss.
% 'bounded' pools the references into at most four groups per observed
% class. This approximation only affects the transport proposal.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','code','short','bounded'})),'Unknown V12 profile.');
o=gdnmf_v11_config(X,K);
o.gram_checks=o.fast_products;
% [inverse temperature, deep weight, base mixing ratio, feedback gain].
% Empirical settings. The rule uses input statistics only.
if isfield(o,'transfer_scale')
    o.transport=[150 .25 10 0];
elseif size(X,1)>size(X,2)
    o.transport=[8 0 5 0];
else
    o.transport=[10 .25 2 5];
end
if strcmp(profile,'code'), o.transport(2)=0; end
if strcmp(profile,'bounded'), o.groups_per_class=4; end
if strcmp(profile,'short'), o.max_iter=2; end
end
