function a=gdnmf_pretrain(X,o,Hseed)
%GDNMF_PRETRAIN Label-free first stage, Eqs. (11)-(16).
% Optional Hseed initializes only the coefficients of the last right NMF.
% Omit it to use the authors' random initialization throughout.
if nargin<2, o=gdnmf_paper_config(); end
if nargin<3, Hseed=[]; end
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
if ~isempty(Hseed)
    validateattributes(Hseed,{'numeric'},{'real','finite','nonnegative','nonsparse', ...
        'size',[width(o.right),size(X,2)]});
    Hseed=cast(Hseed,o.precision);
    assert(all(isfinite(Hseed(:))) && any(Hseed(:)>0));
end
% Retain the input by copy-on-write so a same-shape permutation cannot
% silently reuse coefficients from the wrong observations.
a=struct('input',X,'width',width,'size',size(X),'warm',~isempty(Hseed),'opts',o);
a.F=cell(1,o.left); a.G=cell(1,o.right);
a.L=cell(1,o.left-1); a.R=cell(1,o.right-1);
a.trace=cell(1,o.left+o.right);
[a.F{1},B,a.trace{1}]=factor(X,k,o,[]);
start=[]; if o.right==1, start=Hseed; end
[a.S,a.G{1},a.trace{2}]=factor(B,k,o,start);
clear B
for i=2:o.left
    [a.F{i},a.L{i-1},a.trace{i+1}]=factor(sqrt(a.F{i-1}),width(i),o,[]);
end
for i=2:o.right
    start=[]; if i==o.right, start=Hseed; end
    [a.R{i-1},a.G{i},a.trace{o.left+i}]=factor(sqrt(a.G{i-1}),width(i),o,start);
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
for t=1:o.pre_iter
    W=W.*((A*H')./(W*gram+tiny));
    W(W<cutoff)=0;
    C=W'*A; D=W'*W;
    H=H.*(C./(D*H+tiny));
    H(H<cutoff)=0; gram=H*H';
    value=a2+sum(double(gram(:)).*double(D(:)))-2*sum(double(C(:)).*double(H(:)));
    if value<sqrt(eps(class(A)))*a2
        value=double(norm(A-W*H,'fro'))^2;
    end
    assert(isfinite(value),'NMF pretraining diverged. Check the input scale.');
    trace(t)=value;
    if t>1 && abs(value-trace(t-1))<o.pre_tol*trace(t-1), break; end
end
trace=trace(1:t);
end
