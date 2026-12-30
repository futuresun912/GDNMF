function H=gdnmf_contract_start(X,H)
%GDNMF_CONTRACT_START Contract high-concentration initial code columns.
% X and H share sample order. Applied to the initial fit only. The
% covariance product never materializes a sample-by-sample affinity.
keep=any(H>0,1);
if nnz(keep)<2, return; end
D=bsxfun(@minus,X,mean(X,2));
r=sqrt(sum(D.^2,1));
D=bsxfun(@rdivide,D,max(r,eps));
q=sqrt(max(0,sum(D.*((D*D')*D),1)));
v=sqrt(r./max(q,eps));
z=(v-mean(v))/max(std(v),eps);
w=exp(min(0,max(-1.5,.5*z-.5)));
Q=H(:,keep);
s=sqrt(sum(Q.^2,1));
Q=bsxfun(@rdivide,Q,s);
mu=mean(Q,2);
if std(v)<=eps(class(v))*max(1,mean(v)), w(:)=1; end
H(:,keep)=bsxfun(@plus,mu,bsxfun(@times,bsxfun(@minus,Q,mu),w(keep)))*mean(s);
end
