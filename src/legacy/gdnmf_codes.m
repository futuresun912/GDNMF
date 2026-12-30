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
separate=isfield(o,'separate') && o.separate;
if separate
    % Fix the ordering using observed indices alone. An arbitrary class
    % renaming must give the same features, even for a randomized decoder.
    labels=gdnmf_observed(idx,labels,K);
    [idx,order]=sort(idx(:)); labels=labels(order);
end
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
s=mean(sqrt(sum(H.^2,1)));
if separate
    % Distances add in quadrature. Do not mix class c into prototype c.
    if isfield(d,'scale'), s=d.scale; end
    H=[H; s*o.balance*D];
else
    % Preserve the V3 preset and its fixed rank for historical comparisons.
    H(end-K+1:end,:)=H(end-K+1:end,:)+s*o.balance*D;
end
H=H/sqrt(1+o.balance^2);
end
