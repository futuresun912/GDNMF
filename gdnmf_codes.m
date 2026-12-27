function H=gdnmf_codes(d,idx,labels,o)
%GDNMF_CODES Optional kernel ridge pretraining on observed columns only.
H=d.H; n=size(H,2); K=d.K;
assert(numel(idx)==numel(labels) && numel(unique(idx))==numel(idx));
if isempty(idx), return; end
validateattributes(idx,{'numeric'},{'vector','integer','positive','<=',n});
validateattributes(labels,{'numeric'},{'vector','integer','positive','<=',K});
validateattributes(o.balance,{'numeric'},{'nonnegative','real','scalar','finite'});
validateattributes(o.ridge,{'numeric'},{'positive','real','scalar','finite'});
validateattributes(o.kernel,{'numeric'},{'positive','integer','scalar','finite'});
validateattributes(o.power,{'numeric'},{'positive','real','scalar','finite'});
if o.balance==0, return; end
Y=full(sparse(double(labels(:)),(1:numel(idx))',1,K,numel(idx)));
Z=d.Z; J=double(Z(:,idx));
B=(J'*J).^o.kernel;
C=Y/(B+o.ridge*eye(numel(idx)));
D=zeros(K,n,class(H));
for b=1:256:n
    I=b:min(b+255,n);
    D(:,I)=cast(max(0,C*((J'*double(Z(:,I))).^o.kernel)).^o.power,class(H));
end
D=bsxfun(@rdivide,D,max(sqrt(sum(D.^2,1)),1e-12));
% Blend into the last K coordinates continuously, keeping total rank fixed.
s=mean(sqrt(sum(H.^2,1)));
H(end-K+1:end,:)=H(end-K+1:end,:)+s*o.balance*D;
H=H/sqrt(1+o.balance^2);
end
