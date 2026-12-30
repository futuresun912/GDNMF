function [H,model]=gdnmf_fit(X,idx,labels,K,opts)
%GDNMF_FIT Two-sided nonnegative factorization (IJCAI 2023, paper 499).
%   [H,M] = gdnmf_fit(X,[],[],K) fits without labels. X is p x n.
%   [H,M] = gdnmf_fit(X,idx,labels,K,opts) takes only the q observed labels
%   in 1:K. A nonzero alpha enables soft supervision. See README for options.
if nargin<5, opts=struct(); end
validateattributes(X,{'numeric'},{'real','2d','nonempty','finite','nonnegative','nonsparse'});
validateattributes(K,{'numeric'},{'scalar','positive','integer','<=',size(X,2)});
o=options(opts);
if islogical(idx)
    assert(isvector(idx) && numel(idx)==size(X,2),'Invalid logical label mask.');
    idx=find(idx);
end
assert(numel(idx)==numel(labels),'Provide only the labels at idx.');
idx=double(idx(:)'); labels=double(labels(:)');
if ~isempty(idx)
    validateattributes(idx,{'double'},{'integer','positive','<=',size(X,2)});
    assert(numel(unique(idx))==numel(idx),'Repeated label indices.');
    validateattributes(labels,{'double'},{'integer','positive','<=',K});
end
if o.alpha==0, idx=[]; labels=[]; end
if isempty(idx), o.alpha=0; end
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister');
X=cast(X,o.precision);
assert(all(isfinite(X(:))) && any(X(:)>0),'X must be finite and nonzero at the chosen precision.');
if isempty(idx)
    Y=zeros(0,0,o.precision);
else
    Y=cast(full(sparse(labels,1:numel(idx),1,K,numel(idx))),o.precision);
end
[M,start]=gd_initialize(X,idx,Y,K,o);
[loss,~,c]=gdnmf_objective(M,X,idx,Y,o.alpha,[],true);
assert(isfinite(loss),'Nonfinite initial objective. Check input scale.');
history=zeros(o.max_iter+1,3); history(1,:)=[loss c.reconstruction c.supervision];
steps=zeros(o.max_iter,1); eta=o.step;
stalls=0; count=0; reason='budget';
for t=1:o.max_iter
    [~,d]=gdnmf_objective(M,X,idx,Y,o.alpha,c);
    % Projected, block-scaled descent for both chains at one iterate.
    % Joint multiplicative direction for the three linear readouts.
    dir=direction(M,d,X,idx,Y,c,o.alpha);
    accepted=false;
    for ls=1:24
        trial=move(M,dir,eta);
        [f,~,next]=gdnmf_objective(trial,X,idx,Y,o.alpha,[],true);
        if isfinite(f) && f<=loss
            accepted=true; break
        end
        eta=.5*eta;
    end
    if ~accepted, reason='line_search'; break; end
    count=t; steps(t)=eta;
    history(t+1,:)=[f next.reconstruction next.supervision];
    relative=(loss-f)/max(loss,eps);
    if relative<=o.tol, stalls=stalls+1; else, stalls=0; end
    M=trial; c=next; loss=f; eta=min(.15,1.3*eta);
    if o.tol>0 && stalls>=o.patience, reason='tolerance'; break; end
end
H=M.H;
if nargout>1
    model.params=M; model.opts=o; model.idx=idx;
    model.history=history(1:count+1,:); model.steps=steps(1:count);
    model.stop=reason; model.G1=c.G{1}; model.start=start;
end
end

function D=direction(M,d,X,idx,Y,c,alpha)
D=d;
D.H=scaled(M.H,d.H);
if ~strcmp(M.branch,'shallow')
    D.F=scaled(M.F,d.F);
    D.S=scaled(M.S,d.S);
    for j=1:numel(M.L), D.L{j}=scaled(M.L{j},d.L{j}); end
    for j=1:numel(M.R), D.R{j}=scaled(M.R{j},d.R{j}); end
    if ~isempty(idx), D.U=mu(M.U,d.U,alpha*(Y*c.G{1}(:,idx)')); end
end
if ~strcmp(M.branch,'deep')
    D.W=mu(M.W,d.W,X*M.H');
    if ~isempty(idx), D.V=mu(M.V,d.V,alpha*(Y*M.H(:,idx)')); end
end
end

function p=mu(x,g,numerator)
% Multiplicative update minus x, normalized to a unit step of 0.05.
p=(x.*(numerator./max(g+numerator,1e-20))-x)*20;
end

function p=scaled(x,g)
p=-g*(norm(x,'fro')/max(norm(g,'fro'),1e-20));
end

function T=move(M,D,s)
T=M;
T.H=max(0,M.H+s*D.H);
if ~strcmp(M.branch,'shallow')
    T.S=max(0,M.S+s*D.S);
    T.F=max(0,M.F+s*D.F);
    for j=1:numel(M.L), T.L{j}=max(0,M.L{j}+s*D.L{j}); end
    for j=1:numel(M.R), T.R{j}=max(0,M.R{j}+s*D.R{j}); end
    T.U=max(0,M.U+min(s,.05)*D.U);
end
if ~strcmp(M.branch,'deep')
    T.W=max(0,M.W+min(s,.05)*D.W);
    T.V=max(0,M.V+min(s,.05)*D.V);
end
end

function o=options(user)
o=struct('init','random','pre_iter',12,'max_iter',20,'tol',1e-5, ...
    'decay_rate',.3,'alpha',1,'seed',17,'precision','single', ...
    'max_L_left',2,'max_L_right',2,'step',.025,'branch','both', ...
    'neighbors',7,'geometry','cosine','guidance',.5,'patience',3);
assert(isstruct(user) && isscalar(user),'Options must be a scalar struct.');
names=fieldnames(user);
for j=1:numel(names)
    k=names{j}; assert(isfield(o,k),'Unknown option %s',k); o.(k)=user.(k);
end
for k={'pre_iter','max_L_left','max_L_right','neighbors','patience'}
    validateattributes(o.(k{1}),{'numeric'},{'positive','integer','scalar','finite'});
end
for k={'max_iter','seed'}
    validateattributes(o.(k{1}),{'numeric'},{'nonnegative','integer','scalar','finite'});
end
for k={'tol','alpha','guidance'}
    validateattributes(o.(k{1}),{'numeric'},{'nonnegative','real','scalar','finite'});
end
for k={'decay_rate','step'}
    validateattributes(o.(k{1}),{'numeric'},{'positive','real','scalar','<=',1});
end
assert(any(strcmp(o.precision,{'double','single'})),'Unknown precision.');
assert(any(strcmp(o.init,{'random','graph','prototype'})),'Unknown initialization.');
assert(any(strcmp(o.branch,{'both','shallow','deep'})),'Unknown branch.');
assert(any(strcmp(o.geometry,{'cosine','log','contrast','hellinger','residual'})),'Unknown geometry.');
end

function [M,H0]=gd_initialize(X,idx,Y,K,o)
% Layerwise square-root targets, equations (11)-(16).
[p,n]=size(X);
k=ceil(min(p,n)*o.decay_rate);
r=k;
for i=2:o.max_L_right, r=ceil(r*o.decay_rate); end
H0=[];
if strcmp(o.init,'graph')
    H0=gd_graph_start(X,idx,Y,K,r,o);
end
M.branch=o.branch;
M.L={}; M.R={}; M.S=[]; M.F=[]; M.U=[]; M.V=[]; M.W=[];
if strcmp(o.branch,'shallow')
    first=o; first.initial=true; [M.W,M.H]=factor(X,r,first,H0);
else
    first=o; first.initial=true; [M.F,B]=factor(X,k,first,[]);
    if o.max_L_right==1, last=H0; else, last=[]; end
    [M.S,M.H]=factor(B,k,o,last);
    for i=2:o.max_L_left
        ranki=ceil(size(M.F,2)*o.decay_rate);
        [M.F,M.L{i-1}]=factor(sqrt(M.F),ranki,o,[]);
    end
    for i=2:o.max_L_right
        ranki=ceil(size(M.H,1)*o.decay_rate);
        if i==o.max_L_right, last=H0; else, last=[]; end
        [M.R{i-1},M.H]=factor(sqrt(M.H),ranki,o,last);
    end
    G=M.H;
    for i=numel(M.R):-1:1, G=(M.R{i}*G).^2; end
    M.U=regress_positive(Y,G(:,idx));
    if ~strcmp(o.branch,'deep')
        % Allocate part of the initial signal to the linear residual branch.
        M.S=M.S*.70;
        M.W=.30*regress_positive(X,M.H);
        M.U=M.U*.50;
    end
end
if ~strcmp(o.branch,'deep')
    M.V=regress_positive(Y,M.H(:,idx));
    if ~strcmp(o.branch,'shallow'), M.V=M.V*.50; end
end
end

function W=regress_positive(A,H)
% A single multiplicative step from the all-ones matrix.
W=bsxfun(@rdivide,A*H',max(sum(H,1)*H',1e-20));
end

function [W,H]=factor(A,k,o,start)
[m,n]=size(A);
tiny=cast(1e-20,class(A));
if isempty(start) && strcmp(o.init,'prototype')
    H=prototype(A,k,o);
    W=regress_positive(A,H);
elseif isempty(start)
    W=rand(m,k,class(A));
    H=rand(k,n,class(A));
else
    H=start;
    W=regress_positive(A,H);
end
prev=inf;
a2=double(norm(A,'fro'))^2;
for t=1:o.pre_iter
    W=W.*((A*H')./max(W*(H*H'),tiny));
    C=W'*A;
    D=W'*W;
    H=H.*(C./max(D*H,tiny));
    if o.tol>0 && mod(t,4)==0
        % Exact squared residual without materializing an m-by-n product.
        cur=a2+sum(sum(H.*(D*H-2*C),'double'),'double');
        if abs(cur-prev)<=o.tol*max(0,prev) && isfinite(prev), break; end
        prev=cur;
    end
end
end

function H=gd_graph_start(X,idx,Y,K,r,o)
% Optional extension, used only for initialization. No n-by-n dense matrix.
% Compute a normalized sparse neighborhood graph in blocks.
n=size(X,2);
if n<3, error('The graph initialization needs at least three samples.'); end
Z=geometry(X,o.geometry);
Z=unit(Z); k=min(n-1,o.neighbors);
J=zeros(k,n); V=J;
for b=1:256:n
    ix=b:min(b+255,n);
    A=max(0,1-Z'*Z(:,ix));
    A(sub2ind(size(A),ix,1:numel(ix)))=Inf;
    if exist('mink','builtin') || exist('mink','file')
        [v,j]=mink(A,k,1);
    else
        [v,j]=sort(A,1); v=v(1:k,:); j=j(1:k,:);
    end
    J(:,ix)=j;
    V(:,ix)=exp(-2*bsxfun(@rdivide,v,max(v(end,:),1e-7)));
end
I=repmat(1:n,k,1);
A=sparse(I(:),J(:),V(:),n,n);
A=A+A'; deg=full(sum(A,1))';
D=spdiags(1./sqrt(deg),0,n,n); B=D*A*D; B=(B+B')*.5;
q=min([K,r,n-1]);
% Use a seeded start for ARPACK and deterministic landmarks.
if n<=250 || q>=n/3
    [E,L]=eig(full(B)); [~,order]=sort(diag(L),'descend'); E=E(:,order(1:q));
else
    pars=struct('tol',1e-7,'maxit',600,'disp',0,'v0',randn(n,1),'p',min(n,max(40,3*q)));
    [E,~,flag]=eigs(B,q,'la',pars);
    if flag~=0, error('Spectral initialization did not converge.'); end
end
T=unit(E');
% Greedy farthest-point landmarks turn signed coordinates into local kernels.
[~,j]=max(deg); far=Inf(1,n); H=zeros(r,n);
for i=1:r
    sim=T(:,j)'*T;
    H(i,:)=max(sim,0).^2;
    far=min(far,1-sim); far(j)=-inf;
    [~,j]=max(far);
end
H=unit(H);
if ~isempty(idx) && o.guidance>0
    % Soft restart diffusion from the same q observations as Eq. (10).
    P=spdiags(1./deg,0,n,n)*A;
    S=zeros(n,K); S(idx,:)=double(Y');
    B=S;
    for i=1:35, B=.95*(P*B)+.05*S; end
    B=unit(B');
    % Align a soft class readout to the warm feature coordinates.
    C=unit(H(:,idx)*double(Y'));
    H=unit(H+o.guidance*(C*B));
end
H=cast(H+.0001,o.precision);
end

function X=unit(X)
X=bsxfun(@rdivide,X,max(sqrt(sum(X.^2,1)),1e-12));
end

function Z=geometry(X,kind)
switch kind
case 'cosine'
    Z=X;
case 'log'
    Z=log(.05+X);
case 'hellinger'
    Z=sqrt(X);
case {'residual','contrast'}
    if strcmp(kind,'contrast')
        % Local contrast normalization on vectorized square grayscale images.
        p=sqrt(size(X,1)); assert(p==floor(p),'Expected square images.');
        d=bsxfun(@minus,(1:p)',1:p);
        F=exp(-.5*(d/2).^2);
        F=cast(bsxfun(@rdivide,F,sum(F,2)),class(X));
        Z=X-blur(X,F);
        Z=Z./sqrt(.0001+blur(Z.^2,F));
        m=8;
    else
        Z=X; m=12;
    end
    Z=bsxfun(@minus,Z,mean(Z,2));
    [U,L]=eig(double(Z*Z')); [~,ix]=sort(diag(L),'descend');
    U=cast(U(:,ix(1:min(m,size(Z,1)-1))),class(Z));
    Z=Z-U*(U'*Z);
end
end

function X=blur(X,F)
p=size(F,1); n=size(X,2);
Y=reshape(F*reshape(X,p,[]),p,p,n);
Z=F*reshape(permute(Y,[2 1 3]),p,[]);
X=reshape(permute(reshape(Z,p,p,n),[2 1 3]),p*p,n);
end

function H=prototype(A,k,o)
% Signed geometry only chooses positive starting coefficients. The fitted
% matrix and its squared reconstruction loss are unchanged.
Z=A;
if isfield(o,'initial')
    Z=geometry(A,o.geometry);
elseif strcmp(o.geometry,'log')
    Z=log(.05+A);
end
Z=unit(bsxfun(@minus,Z,mean(Z,2)));
n=size(Z,2);
C=Z(:,randperm(n,k));
for j=1:3
    [~,group]=max(C'*Z,[],1);
    P=cast(full(sparse(1:n,group,1,n,k)),class(A));
    C=unit(Z*P+.05*C);
end
S=C'*Z;
H=unit(exp(4*bsxfun(@minus,S,max(S,[],1))))+cast(1e-5,class(A));
end
