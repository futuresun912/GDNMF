function H=gdnmf_warm(cache,idx,y,o)
%GDNMF_WARM Fixed-width graph initialization. y contains observed labels only.
H=cache.H; K=cache.K; [r,n]=size(H);
assert(numel(idx)==numel(y) && numel(idx)==numel(unique(idx)), ...
    'Expected exactly one observed label per distinct sample index.');
if isempty(idx), return; end
validateattributes(idx,{'numeric'},{'vector','integer','positive','<=',n});
validateattributes(y,{'numeric'},{'vector','integer','positive','<=',K});
validateattributes(o.restart,{'numeric'},{'scalar','>',0,'<=',1});
validateattributes(o.power,{'numeric'},{'scalar','positive','finite'});
validateattributes(o.diffusion,{'numeric'},{'integer','positive','scalar'});
validateattributes(o.guidance,{'numeric'},{'scalar','nonnegative','finite'});

if o.guidance==0, return; end
S=full(sparse(double(idx(:)),double(y(:)),1,n,K));
if numel(idx)<2*K
    % A very small labeled set may omit most classes. Only move represented
    % examples toward their within-class feature prototype in this case.
    Q=cast(S(idx,:)',class(H)); C=unit(H(:,idx)*Q');
    H(:,idx)=unit(H(:,idx)+o.guidance*C*Q);
    return
end
if isfield(o,'reference_layout') && o.reference_layout
    % Reference for the archived before/after timing only.
    B=S;
    for j=1:o.diffusion, B=(1-o.restart)*(cache.P*B)+o.restart*S; end
else
    B=gdnmf_diffuse(cache.P,S,o.diffusion,o.restart);
end
% Reserve the last K coordinates for soft class evidence. Unreached
% samples retain a unit feature vector and receive no class assignment.
D=cast(unit((B').^o.power),class(H));
if r>=2*K
    A=unit(H(1:r-K,:));
    H=unit([A;o.guidance*D]);
    cold=~any(D,1); H(:,cold)=cache.H(:,cold);
else
    Q=cast(S(idx,:)',class(H));
    H=unit(H+o.guidance*(unit(H(:,idx)*Q')*D));
end
end

function X=unit(X)
X=bsxfun(@rdivide,X,max(sqrt(sum(X.^2,1)),1e-18));
end
