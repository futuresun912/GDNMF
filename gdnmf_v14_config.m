function o=gdnmf_v14_config(X,K,profile)
%GDNMF_V14_CONFIG Predict the chain update before moving the shared code.
% joint     one transform-first prediction, three safeguarded sweeps
% parallel  same starting factors, radii and mixing, no prediction
% matched   V14 refinement from the original V13 starting factors
% contrast  experimental fourth-root warm-up for tall inputs
% lean      reduced pretraining, same three-sweep refinement
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','parallel','matched','lean','contrast'})),'Unknown V14 profile.');
o=gdnmf_v13_config(X,K);
o.predict_chains=~strcmp(profile,'parallel');
o.sketch_start=false;
if ~strcmp(profile,'matched')
    if size(X,1)>size(X,2) && o.root_warmup
        o.sketch_start=true;
    elseif o.root_warmup
        % The last right subproblem retains its independent budget.
        o.pre_iter=3;
    end
    if strcmp(profile,'contrast')
        assert(o.sketch_start,'Contrast profile requires a tall input and root warm-up.');
        o.sketch_start=false;
        o.quarter_root=true;
        o.pre_iter=5; o.right_iter=5;
    end
    if strcmp(profile,'lean')
        o.pre_iter=ceil(o.pre_iter/2);
        o.right_iter=ceil(o.right_iter/2);
    end
end
% Empirical balance for the sharp uncentered transport regime. Never
% condition these values on the label values, seed or freeze flags.
if isfield(o,'transfer_scale')
    o.radii=1.5*o.radii;
    o.transport(3)=18;
end
end
