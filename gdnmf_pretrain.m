function a=gdnmf_pretrain(X,o,Hseed,Bseed)
%GDNMF_PRETRAIN Label-free first stage, Eqs. (11)-(16).
% Optional Hseed initializes only the coefficients of the last right NMF.
% Optional Bseed initializes only the first linear coefficient matrix B.
% Omit both seeds to use random coefficients. Optional identity_bridge
% solves B = S*G1 exactly. right_iter sets the final right MU budget.
if nargin<2, o=gdnmf_paper_config(); end
if nargin<3, Hseed=[]; end
if nargin<4, Bseed=[]; end
if isfield(o,'momentum')
    validateattributes(o.momentum,{'numeric'},{'real','scalar','nonnegative','<',1});
end
if isfield(o,'right_iter')
    validateattributes(o.right_iter,{'numeric'},{'scalar','positive','integer','finite'});
end
if ~isfield(o,'identity_bridge'), identity=false; else, identity=o.identity_bridge; end
validateattributes(identity,{'logical'},{'scalar'});
validateattributes(X,{'numeric'},{'2d','nonempty','real','finite','nonnegative','nonsparse'});
assert(any(strcmp(o.precision,{'single','double'})));
for name={'left','right','pre_iter'}
    validateattributes(o.(name{1}),{'numeric'},{'scalar','positive','integer','finite'});
end
validateattributes(o.seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-1});
validateattributes(o.decay_rate,{'numeric'},{'scalar','real','finite','positive','<=',1});
validateattributes(o.pre_tol,{'numeric'},{'scalar','real','finite','nonnegative'});
X=cast(X,o.precision); assert(all(isfinite(X(:))) && any(X(:)>0));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.seed,'twister');
r=o.decay_rate; k=ceil(min(size(X))*r);
width=zeros(1,max(o.left,o.right)); width(1)=k;
for i=2:numel(width), width(i)=ceil(width(i-1)*r); end
if ~isempty(Bseed)
    validateattributes(Bseed,{'numeric'},{'real','finite','nonnegative','nonsparse','size',[k,size(X,2)]});
    Bseed=cast(Bseed,o.precision);
    assert(all(isfinite(Bseed(:))) && any(Bseed(:)>0));
end
if ~isempty(Hseed)
    validateattributes(Hseed,{'numeric'},{'real','finite','nonnegative','nonsparse', ...
        'size',[width(o.right),size(X,2)]});
    Hseed=cast(Hseed,o.precision);
    assert(all(isfinite(Hseed(:))) && any(Hseed(:)>0));
end
% Retain the input by copy-on-write so a same-shape permutation cannot
% silently reuse coefficients from the wrong observations.
a=struct('input',X,'width',width,'size',size(X),'warm',~isempty(Hseed)||~isempty(Bseed),'opts',o);
a.F=cell(1,o.left); a.G=cell(1,o.right);
a.L=cell(1,o.left-1); a.R=cell(1,o.right-1);
a.trace=cell(1,o.left+o.right);
[a.F{1},B,a.trace{1}]=factor(X,k,o,Bseed);
start=[]; if o.right==1, start=Hseed; end
if identity
    % B already has exactly k nonnegative rows. I*B attains zero
    % residual in this square subproblem. S is trainable in refinement.
    assert(isempty(start),'An exact bridge cannot also fix a first-layer seed.');
    a.S=eye(k,class(B)); a.G{1}=B; a.trace{2}=[];
else
    [a.S,a.G{1},a.trace{2}]=factor(B,k,o,start);
end
clear B
for i=2:o.left
    [a.F{i},a.L{i-1},a.trace{i+1}]=factor(sqrt(a.F{i-1}),width(i),o,[]);
end
for i=2:o.right
    start=[]; if i==o.right, start=Hseed; end
    options=o;
    if i==o.right && isfield(o,'right_iter'), options.pre_iter=o.right_iter; end
    [a.R{i-1},a.G{i},a.trace{o.left+i}]=factor(sqrt(a.G{i-1}),width(i),options,start);
end
end

function [W,H,trace]=factor(A,k,o,H)
% Same MU products as the released my_nmf, associated through k-by-k
% Gram matrices. Compute ||A-WH||^2 using products already needed by MU.
[m,n]=size(A); W=rand(m,k,class(A));
if isempty(H), H=rand(k,n,class(A)); end
trace=zeros(o.pre_iter,1);
tiny=cast(eps,class(A));
% Avoid slow subnormal products during long single-precision runs.
% The cutoff is about 1e-19 (single) or 1e-154 (double).
cutoff=sqrt(realmin(class(A)));
a2=sum(double(A(:)).^2); gram=H*H';
% Optional extrapolation only changes the input to an ordinary MU
% sweep. Reject any extrapolated sweep that increases the residual.
momentum=0;
if isfield(o,'momentum'), momentum=o.momentum; end
if momentum>0, prevW=W; prevH=H; end
for t=1:o.pre_iter
    boost=momentum>0 && t>1;
    if momentum>0, lastW=W; lastH=H; end
    if boost
        W=max(.1*W,W+momentum*(W-prevW));
        H=max(.1*H,H+momentum*(H-prevH));
        gram=H*H';
    end
    while true
        W=W.*((A*H')./(W*gram+tiny));
        W(W<cutoff)=0;
        C=W'*A; D=W'*W;
        H=H.*(C./(D*H+tiny));
        H(H<cutoff)=0; gram=H*H';
        value=a2+sum(double(gram(:)).*double(D(:)))-2*sum(double(C(:)).*double(H(:)));
        if value<sqrt(eps(class(A)))*a2
            value=double(norm(A-W*H,'fro'))^2;
        end
        if ~boost || (isfinite(value) && value<=trace(t-1)), break; end
        W=lastW; H=lastH; gram=H*H'; boost=false;
    end
    assert(isfinite(value),'NMF pretraining diverged. Check the input scale.');
    if momentum>0
        if t>1 && value>trace(t-1)
            W=lastW; H=lastH; t=t-1; break
        end
        prevW=lastW; prevH=lastH;
    end
    trace(t)=value;
    if t>1 && abs(value-trace(t-1))<o.pre_tol*trace(t-1), break; end
end
trace=trace(1:t);
end
