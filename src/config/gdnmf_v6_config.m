function o=gdnmf_v6_config(profile,X,K)
%GDNMF_V6_CONFIG Two-stage solver with calibrated nonnegative readouts.
% No arguments retains V5 iteration limits, alpha and decay.
% 'full' and 'fast' are short-budget profiles. Neither creates a seed.
% Optional X and K select the smallest published decay whose two-layer
% output can represent K coordinates, when such a decay exists.
if nargin<1, profile='paper'; end
o=gdnmf_paper_config(); o.readout_steps=1;
% Set true to zero subnormal entries after each W/U/V update. This can
% speed up long runs on some CPUs and can change the optimization path.
o.flush_readouts=false;
o.calibrate=true; o.safeguard=true; o.accurate=true;
switch profile
case 'paper'
case {'full','fast'}
    o.alpha=10; o.pre_iter=8; o.max_iter=8;
    if strcmp(profile,'fast')
        o.max_iter=4; o.readout_steps=2;
    end
otherwise
    error('Unknown V6 profile.');
end
if nargin>1
    assert(nargin==3,'Pass both X and K for adaptive width.');
    validateattributes(X,{'numeric'},{'nonempty','2d'});
    validateattributes(K,{'numeric'},{'positive','integer','scalar','<=',size(X,2)});
    grid=(3:7)/10;
    hit=find(ceil(ceil(min(size(X))*grid).*grid)>=K,1);
    assert(~isempty(hit),'No admissible width on the grid. Use a fixed profile.');
    o.decay_rate=grid(hit);
end
end
