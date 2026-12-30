function o=gdnmf_v9_config(X,K,profile)
%GDNMF_V9_CONFIG Graph-free refinement with balanced code directions.
% 'matched' changes only refinement, leaving the V8 start untouched.
% 'joint' also adapts pretraining to matrix shape and column energy.
if nargin<3, profile='joint'; end
assert(any(strcmp(profile,{'joint','matched'})),'Unknown V9 profile.');
o=gdnmf_v8_config(X,K);
o.balance_gradient=true; o.step=.05; o.max_iter=3;
o.head_steps=4; o.flush_readouts=true;
if strcmp(profile,'matched'), return; end
% Heuristics developed on public benchmarks, independent of labels.
[p,n]=size(X);
if n<p
    % At the smallest decay a tall matrix can leave only K coordinates.
    o.decay_rate=.7; o.damping=1; o.pre_iter=8; o.right_iter=8;
elseif o.root_warmup
    e=double(sum(single(X).^2,1));
    if std(e)<=.01*mean(e)
        % Feature rows may have different spreads even for equal-energy
        % observations. Only rescale the auxiliary square-root fit.
        o.scale_warmup=true; o.damping=.3;
    end
end
end
