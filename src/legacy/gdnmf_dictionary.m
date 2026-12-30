function d=gdnmf_dictionary(X,K,o)
%GDNMF_DICTIONARY Build a feature-only spherical dictionary, without labels.
% X is features by samples. All transforms affect pretraining only.
% Optional o.fast uses grouped sums in spherical Lloyd updates and avoids
% large intermediate squared arrays in Octave. Roundoff may change ties.
validateattributes(X,{'numeric'},{'real','2d','nonempty','nonnegative','finite','nonsparse'});
validateattributes(K,{'numeric'},{'integer','scalar','positive','<',size(X,2)});
n=size(X,2); r=o.rank;
validateattributes(r,{'numeric'},{'integer','scalar','>=',K,'<=',n});
assert(any(strcmp(o.precision,{'single','double'})));
X=cast(X,o.precision); assert(all(isfinite(X(:))) && any(X(:)>0));
validateattributes(o.lloyd,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(o.beta,{'numeric'},{'scalar','positive','real','finite'});
if ~isfield(o,'fast'), o.fast=false; end
validateattributes(o.fast,{'numeric','logical'},{'real','scalar'});
assert(o.fast==0 || o.fast==1,'Expected o.fast to be a Boolean flag.');
Z=features(X,K,o.map,o.fast);
validateattributes(o.banks,{'numeric'},{'positive','integer','scalar','finite'});
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.dictionary_seed,'twister');
if o.banks==1
    C=landmarks(Z,r);
    H=encode(Z,C,o);
else
    assert(o.compress,'Multiple banks require compression.');
    H=zeros(r*o.banks,n,o.precision);
    for t=1:o.banks
        H((t-1)*r+(1:r),:)=encode(Z,Z(:,randperm(n,r)),o);
    end
end
if o.compress
    % Basis of the stacked dictionary. A thin SVD avoids forming the
    % sample Gram matrix. Lift the leading codes isometrically into r rows.
    B=bsxfun(@rdivide,H,max(sum(H,2),1e-8));
    [U,S,V]=svd(B,'econ');
    threshold=max(size(B))*eps(class(B))*S(1,1);
    k=min(ceil(.7*K),max(1,nnz(diag(S)>threshold)));
    [Q,~]=qr(U(1:r,1:k),0);
    H=Q*unit(V(:,1:k)');
    H=bsxfun(@minus,H,min(H,[],2))+cast(1e-5,o.precision);
end
d=struct('H',H,'Z',Z,'K',K);
end

function C=landmarks(Z,r)
n=size(Z,2);
[~,j]=max(mean(Z,2)'*Z);
C=zeros(size(Z,1),r,class(Z)); far=inf(1,n,class(Z));
for i=1:r
    C(:,i)=Z(:,j);
    far=min(far,1-C(:,i)'*Z); far(j)=-Inf;
    [~,j]=max(far);
end
end

function A=encode(Z,C,o)
r=size(C,2); n=size(Z,2);
for i=1:o.lloyd
    [~,group]=max(C'*Z,[],1);
    if o.fast
        % Each column belongs to exactly one cluster. Sum its members
        % directly, including a zero sum for any empty cluster.
        T=zeros(size(C),class(Z));
        for j=1:r
            T(:,j)=sum(Z(:,group==j),2);
        end
        C=unit(T+.05*C,true);
    else
        P=cast(full(sparse((1:n)',group(:),1,n,r)),o.precision);
        C=unit(Z*P+.05*C);
    end
end
S=C'*Z;
A=unit(exp(o.beta*bsxfun(@minus,S,max(S,[],1))));
end

function Z=features(X,K,kind,fast)
switch kind
case 'mirror'
    assert(size(X,1)==1024,'Expected vectorized 32-by-32 images.');
    n=size(X,2);
    J=reshape(flip(reshape(X,32,32,n),2),[],n);
    A=unit(bsxfun(@minus,X,mean(X,2)),fast);
    B=unit(bsxfun(@minus,J,mean(J,2)),fast);
    G=spatial_gradient(X,fast); D=spatial_gradient(J,fast);
    % Sort within each row of a single image, never across observations.
    Q=reshape(sort(reshape(X,32,32,n),2),[],n);
    W=unit(bsxfun(@minus,Q,mean(Q,2)),fast); R=spatial_gradient(Q,fast);
    F=unit([A+B;G+D;abs(A-B);abs(G-D)],fast);
    Z=unit([F;unit([W;R],fast)],fast);
case {'partial','logpca'}
    if strcmp(kind,'logpca'), X=log(.05+X); end
    X=bsxfun(@minus,X,mean(X,2));
    if strcmp(kind,'partial')
        [V,L]=eig(double(X*X')); [s,j]=sort(diag(L),'descend'); k=min(5*K,size(X,1));
        T=bsxfun(@rdivide,V(:,j(1:k))'*double(X),max(max(s(1:k),0).^.25,1e-8));
    else
        [~,L,V]=svd(X,'econ'); k=min([K,size(L,1),size(L,2)]);
        T=L(1:k,1:k)*V(:,1:k)';
    end
    Z=unit(cast(T,class(X)));
otherwise
    Z=unit(geometry(X,kind));
end
end
function X=unit(X,fast)
if nargin>1 && fast && exist('OCTAVE_VERSION','builtin')
    t=sumsq(X,1);
else
    t=sum(X.^2,1);
end
X=bsxfun(@rdivide,X,max(sqrt(t),1e-12));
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

function Z=spatial_gradient(X,fast)
 img=blur(X,cast(exp(-.5*(((1:32)'-(1:32))/1.5).^2),class(X)));
 img=reshape(img,32,32,[]);
 h=img(2:end,1:end-1,:)-img(1:end-1,1:end-1,:);
 v=img(1:end-1,2:end,:)-img(1:end-1,1:end-1,:);
 rr=sqrt(h.^2+v.^2+.001);
 Z=unit(reshape(cat(1,h./rr,v./rr),[],size(X,2)),fast);
end
