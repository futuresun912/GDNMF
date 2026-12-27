function [ids,order]=gdnmf_observed(idx,labels,K)
%GDNMF_OBSERVED Assign class channels in order of first observed sample.
% order maps canonical head rows back to the supplied class vocabulary.
[~,p]=sort(idx(:));
labels=double(labels(:));
[v,first]=unique(labels(p),'first');
[~,q]=sort(first);
order=[v(q); setdiff((1:K)',v)];
inverse=zeros(K,1); inverse(order)=1:K;
ids=inverse(labels);
end
