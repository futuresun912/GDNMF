function o=gdnmf_v15_config(X,K,profile)
%GDNMF_V15_CONFIG Joint refinement with a reconstruction-aware direction.
% 'joint'   residual similarity plus supervised step recovery (default)
% 'restart' step recovery alone, with V14 parallel directions
% 'metric'  new direction alone, with V14 parallel backtracking
% 'tangent' joint with radial components removed from transform directions
% All four options share V14 parallel pretraining and unsupervised fits.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','restart','metric','tangent'})),'Unknown V15 profile.');
o=gdnmf_v14_config(X,K,'parallel');
if strcmp(profile,'tangent'), o.tangent_chains=true; end
o.recover_step=~strcmp(profile,'metric');
% Absolute weight of a second cosine logit. Choose from the existing
% input regimes only, independent of labels, seed and trainable mask.
if ~strcmp(profile,'restart')
    if ~o.root_warmup
        o.residual_view='basis'; o.residual_logit=6;
    elseif o.contract_start
        o.residual_view='error'; o.residual_logit=6;
    else
        o.residual_view='code';
        o.residual_logit=1+double(o.row_tangent);
    end
end
end
