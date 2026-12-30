function delta=gdnmf_balanced_transfer(H,E,J,v,beta,limit)
%GDNMF_BALANCED_TRANSFER Mass-corrected observed gradients in two views.
% The logit uses only the current code and reconstruction residual. First
% normalize over observed references. Divide by each reference's total
% mass, then renormalize each query. This is one balancing pass.
% limit caps retained weights, in elements. Over budget, recompute the
% same blocks in the second pass. No n-by-n query kernel is needed here.
if nargin<6, limit=2^22; end
validateattributes(limit,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(beta,{'numeric'},{'vector','numel',2,'nonnegative','finite','real'});
n=size(H,2); q=numel(J);
validateattributes(J,{'numeric'},{'vector','nonempty','integer','positive','<=',n});
assert(all(diff(double(J(:)))>0) || numel(unique(J))==q,'Duplicate observed indices.');
assert(size(E,2)==n && isequal(size(v),[size(H,1) q]) && ...
    isa(E,class(H)) && isa(v,class(H)),'Incompatible transfer matrices.');
H=unit(H); E=unit(E);
L=H(:,J)'; R=E(:,J)';
v=bsxfun(@minus,v,mean(v,1));
keep=q*n<=limit;
width=min(256,n);
weights=cell(1,ceil(n/width)*double(keep));
mass=zeros(q,1,class(H));
for first=1:width:n
    j=first:min(first+width-1,n);
    W=attention(L,R,H(:,j),E(:,j),beta);
    mass=mass+sum(W,2);
    if keep, weights{1+(first-1)/width}=W; end
end
mass=max(mass,eps(class(H)));
delta=zeros(size(H),class(H));
for first=1:width:n
    j=first:min(first+width-1,n);
    if keep
        W=weights{1+(first-1)/width};
    else
        W=attention(L,R,H(:,j),E(:,j),beta);
    end
    W=bsxfun(@rdivide,W,mass);
    delta(:,j)=v*bsxfun(@rdivide,W,sum(W,1));
end
end

function W=attention(L,R,H,E,beta)
A=beta(1)*(L*H)+beta(2)*(R*E);
W=exp(bsxfun(@minus,A,max(A,[],1)));
W=bsxfun(@rdivide,W,sum(W,1));
end

function A=unit(A)
A=bsxfun(@minus,A,mean(A,2));
A=bsxfun(@rdivide,A,max(sqrt(sum(A.^2,1)),1e-8));
end
