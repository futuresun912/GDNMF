function [H,info]=gdnmf_spectral(X,K,o)
%GDNMF_SPECTRAL Dataset-independent graph code for early or late starts.
% Only uses the feature matrix and the number of clusters. No graph terms
% are added to the model. The original X is still the reconstruction target.
% Peak workspace includes a min(p,n)^2 covariance and n-by-256 blocks.
validateattributes(X,{'numeric'},{'real','finite','nonnegative','nonsparse','2d','nonempty'});
[p,n]=size(X);
assert(any(max(X,[],2)~=min(X,[],2)),'Identical samples have no spectral geometry.');
validateattributes(K,{'numeric'},{'scalar','integer','>=',2,'<',n});
validateattributes(o.decay_rate,{'numeric'},{'scalar','positive','<=',1});
validateattributes(o.right,{'numeric'},{'scalar','integer','positive','finite'});
assert(any(strcmp(o.precision,{'single','double'})));
old=rng; guard=onCleanup(@()rng(old)); %#ok<NASGU>
r=min(p,n);
for j=1:o.right, r=ceil(r*o.decay_rate); end
q=min(K,r); k=min([n-1,32,max(2,round(1.8*sqrt(n/K)))]);
Z=double(X); Z=bsxfun(@minus,Z,mean(Z,2));
if p<=n, B=Z*Z'; else, B=Z'*Z; end
[U,L]=eig((B+B')/2);
[s,ix]=sort(diag(L),'descend');
t=min(4*K,nnz(s>max(s(1)*1e-10,0)));
assert(t>0,'Cannot construct a spectral initializer from identical columns.');
if p<=n
    C=U(:,ix(1:t))'*Z;
else
    C=bsxfun(@times,U(:,ix(1:t))',sqrt(s(1:t)));
end
% Eigenvalues are squared singular values. The retained coordinates
% have singular values raised to 1-2*whitening before normalization.
whitening=.25;
if isfield(o,'whitening'), whitening=o.whitening; end
validateattributes(whitening,{'numeric'},{'scalar','real','finite','>=',0,'<=',.5});
C=unit(bsxfun(@rdivide,C,s(1:t).^whitening));
clear B U Z L
row=zeros(k,n); w=row;
for f=1:256:n
    j=f:min(f+255,n); D=max(0,2-2*(C'*C(:,j)));
    offset=(0:numel(j)-1)*n;
    D(j+offset)=Inf;
    for v=1:k
        [w(v,j),row(v,j)]=min(D,[],1);
        D(row(v,j)+offset)=Inf;
    end
end
scale=sqrt(w(k,:)'+1e-10);
col=repmat(1:n,k,1);
A=sparse(row(:),col(:),exp(-w(:)./(scale(row(:)).*scale(col(:)))),n,n);
A=(A+A')*.5;
degree=sum(A,2);
% Repeated neighbours can have zero local bandwidth. If every edge
% underflows, an isolated vertex should retain its own stationary mode.
isolated=find(degree==0);
if ~isempty(isolated)
    A=A+sparse(isolated,isolated,ones(numel(isolated),1),n,n);
    degree(isolated)=1;
end
L=spdiags(1./sqrt(degree),0,n,n);
A=L*A*L; A=(A+A')*.5;
% A single Krylov start may miss part of an exactly repeated
% eigenvalue even when eigs reports convergence. Keep each connected
% component's stationary vector explicitly before solving the complement.
[pcol,~,edges,~]=dmperm(A+speye(n));
nc=numel(edges)-1;
safe=true;
if isfield(o,'preserve_components')
    safe=o.preserve_components;
    validateattributes(safe,{'logical'},{'scalar'});
end
if safe && nc>1
    group=zeros(n,1);
    for b=1:nc, group(pcol(edges(b):edges(b+1)-1))=b; end
    mass=accumarray(group,degree);
    B=sparse((1:n)',group,sqrt(degree./mass(group)),n,nc);
    if nc>q
        % The leading eigenspace itself exceeds the requested width.
        % Use a fixed orthogonal projection so no component is dropped.
        rng(947,'twister');
        [Q,~]=qr(randn(nc,q),0);
        V=B*Q; s=ones(q,1);
    elseif nc==q
        V=full(B); s=ones(q,1);
    else
        [W,s]=leading(A,q-nc,B);
        V=[full(B),W]; s=[ones(nc,1);s];
    end
else
    [V,s]=leading(A,q,[]);
end
gap=norm(A*V-bsxfun(@times,V,s'),'fro')/sqrt(q);
assert(isfinite(gap) && gap<=1e-5,'Inaccurate spectral basis.');
A=unit(bsxfun(@times,V',max(0,s).^3));
info=struct('components',t,'neighbors',k,'rank',q,'width',r, ...
    'connected',nc,'stationary',nnz(abs(1-s)<1e-9),'residual',gap);
[~,~,piv]=qr(A,'vector'); Q=A(:,piv(1:q));
for i=1:6
    [U,~,V]=svd(Q,'econ');
    P=max((U*V')'*A,0); Q=A*P';
end
P=unit(P);
% Repeated rows with inverse square-root weights preserve distances.
ix=mod(0:r-1,q)+1;
count=accumarray(ix(:),1,[q 1]);
H=cast(bsxfun(@rdivide,P(ix,:),sqrt(count(ix(:))))+1e-4,o.precision);
end

function X=unit(X)
X=bsxfun(@rdivide,X,max(sqrt(sum(X.^2,1)),eps));
end

function [V,s]=leading(A,q,B)
n=size(A,1); count=q+min(20,q);
if n<512 || 2*count>=n
    if isempty(B), [V,D]=eig(full(A));
    else, [V,D]=eig(full(A-2*(B*B'))); end
else
    opt=struct('v0',sin((1:n)'),'tol',1e-9,'maxit',500);
    if exist('OCTAVE_VERSION','builtin'), which='la'; else, which='largestreal'; end
    if isempty(B)
        [V,D,flag]=eigs(A,count,which,opt);
    else
        % Map each known eigenvalue +1 to -1 with a sparse projector.
        % Avoid forming B*B' for large components.
        opt.issym=true; opt.isreal=true;
        op=@(x)A*x-2*(B*(B'*x));
        [V,D,flag]=eigs(op,n,count,which,opt);
    end
    assert(flag==0,'Spectral initialization did not converge.');
end
[s,ix]=sort(diag(D),'descend'); V=V(:,ix(1:q)); s=s(1:q);
end
