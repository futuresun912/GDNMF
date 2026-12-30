function o=gdnmf_v11_config(X,K,profile)
%GDNMF_V11_CONFIG Joint steps with distinct relative radii for S, F/L, R.
% The 'uniform' control replaces the three radii by their common RMS.
% It preserves the squared relative-step budget of the two-layer model.
% The 'short' profile truncates the exact joint trajectory at two sweeps.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','uniform','short'})),'Unknown V11 profile.');
o=gdnmf_v10_config(X,K);
o.freeze_left=false; o.freeze_right=false;
o.gram_checks=o.fast_products && o.root_warmup;
o.row_tangent=false;
% Empirical schedules based only on the same input properties as V10.
% No label or ablation flag enters this choice.
if ~o.root_warmup
    o.step=.25; o.step_cap=.25; o.rec_growth=0;
    o.radii=[.05 .12 .16];
elseif size(X,1)>size(X,2)
    o.step=.10; o.step_cap=.10; o.rec_growth=0;
    o.row_tangent=true;
    o.radii=[.20 .20 .20];
elseif o.contract_start
    o.step=.20; o.step_cap=.60; o.rec_growth=20;
    o.radii=[.05 .10 .14];
else
    o.step=.05; o.step_cap=.20; o.rec_growth=35;
    o.radii=[.15 .30 .30];
end
if strcmp(profile,'uniform')
    common=sqrt(mean(o.radii([1 2 2 3]).^2));
    o.radii(:)=common;
elseif strcmp(profile,'short')
    o.max_iter=2;
end
end
