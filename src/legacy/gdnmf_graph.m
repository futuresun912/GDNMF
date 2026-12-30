function cache=gdnmf_graph(X,K,o)
%GDNMF_GRAPH Build reusable feature-only warm starts for paired studies.
% No training or evaluation labels enter this code.
validateattributes(X,{'numeric'},{'real','2d','nonempty','nonnegative','finite','nonsparse'});
validateattributes(K,{'numeric'},{'integer','positive','scalar','<',size(X,2)});
rng0=rng; restore=onCleanup(@()rng(rng0)); %#ok<NASGU>
assert(any(strcmp(o.precision,{'single','double'})),'Unknown precision.');
rng(o.graph_seed,'twister'); X=cast(X,o.precision); r=o.rank;
assert(all(isfinite(X(:))) && any(X(:)>0),'Expected finite, nonzero data at the chosen precision.');
validateattributes(r,{'numeric'},{'integer','positive','scalar','<=',size(X,2)});
validateattributes(o.neighbors,{'numeric'},{'integer','positive','scalar'});
validateattributes(o.sharpness,{'numeric'},{'positive','scalar','finite'});
% Store sparse edges. Small eigenproblems use dense matrices.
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
if n<=250 || (q>=n/3 && n<=1000)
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
% With more disconnected components than requested eigenvectors a
% component can have zero projection. Do not create dead latent columns.
zero=~any(H,1);
H(:,zero)=1/sqrt(r);
H=unit(H);
cache.H=cast(H,o.precision);
A=A.^o.sharpness;
z=full(sum(A,2)); assert(all(z>0) && all(isfinite(z)),'Invalid diffusion scale.');
cache.P=spdiags(1./z,0,n,n)*A;
cache.K=double(K);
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
otherwise
    error('Unknown geometry.');
end
end

function X=blur(X,F)
p=size(F,1); n=size(X,2);
Y=reshape(F*reshape(X,p,[]),p,p,n);
Z=F*reshape(permute(Y,[2 1 3]),p,[]);
X=reshape(permute(reshape(Z,p,p,n),[2 1 3]),p*p,n);
end
