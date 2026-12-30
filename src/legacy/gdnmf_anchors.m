function d=gdnmf_anchors(X,K,o)
%GDNMF_ANCHORS Optional spectral compression in prototype coordinates.
% No sample labels or dense sample-by-sample matrix are required.
d=gdnmf_dictionary(X,K,o);
H=d.H;
switch o.embedding
case 'raw'
    return
case 'anchor'
    % A is column stochastic. Diagonalize the normalized prototype affinity
    % D^(-1/2) A A' D^(-1/2), then encode each observation in its top space.
    A=bsxfun(@rdivide,H,max(sum(H,1),1e-12));
    A=bsxfun(@rdivide,A,max(sqrt(sum(A,2)),1e-12));
case 'compact'
    A=bsxfun(@minus,H,mean(H,2));
otherwise
    error('Unknown prototype embedding.');
end
B=A*A'; [U,L]=eig(double(B+B'));
[s,order]=sort(diag(L),'descend');
k=min(K,nnz(s>max(s)*eps(class(H))*size(B,1)));
if k==0, return; end
U=U(:,order(1:k));
% Pick signs consistently before the nonnegative translation.
[~,ix]=max(abs(U),[],1);
U=bsxfun(@times,U,sign(U(ix+(0:k-1)*size(U,1))));
T=cast(U',class(H))*A;
if strcmp(o.embedding,'anchor')
    T=bsxfun(@rdivide,T,max(sqrt(sum(T.^2,1)),1e-12));
    % Align the spectral basis to the positive orthant by alternating
    % orthogonal Procrustes and nonnegative projection.
    [~,j]=max(sum(A.^2,1)); Q=zeros(k,k,class(T)); far=inf(1,size(T,2));
    for i=1:k
        Q(:,i)=T(:,j);
        far=min(far,1-double(Q(:,i)'*T)); far(j)=-inf;
        [~,j]=max(far);
    end
    for i=1:4
        [L,~,R]=svd(Q,'econ');
        P=max(0,(L*R')'*T);
        Q=T*P';
    end
    P(:,~any(P,1))=1/sqrt(k);
    d.H=bsxfun(@rdivide,P,max(sqrt(sum(P.^2,1)),1e-12));
    return
end
d.scale=mean(sqrt(sum(H.^2,1)));
d.H=bsxfun(@minus,T,min(T,[],2))+cast(1e-5,class(H));
end
