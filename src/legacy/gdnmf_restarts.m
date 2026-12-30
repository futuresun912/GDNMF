function [H,m,log]=gdnmf_restarts(X,idx,labels,K,o,count)
%GDNMF_RESTARTS Return a single fitted code, minimizing final training loss.
% The first fit uses o.seed. Additional independent random initializations
% keep the same data, observed labels and optimizer settings. Ties favor
% the first fit. Clustering and unobserved labels play no part in selection.
if nargin<5 || isempty(o), o=gdnmf_v13_config(X,K); end
if nargin<6, count=3; end
validateattributes(count,{'numeric'},{'scalar','integer','real','finite','positive'});
validateattributes(o.seed,{'numeric'},{'scalar','integer','real','>=',0,'<=',2^32-1});
seed=double(o.seed);
log=struct('seeds',zeros(count,1),'losses',zeros(count,1),'winner',0);
best=inf;
for j=1:count
    o.seed=mod(seed+1000003*(j-1),2^32);
    [trial,fit]=gdnmf_paper(X,idx,labels,K,o);
    loss=fit.history(end,1);
    log.seeds(j)=o.seed; log.losses(j)=loss;
    if loss<best
        H=trial; m=fit; log.winner=j; best=loss;
    end
end
assert(log.winner>0,'No finite model.');
end
