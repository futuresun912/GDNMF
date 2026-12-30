function pool=gdnmf_reference_groups(labels,perClass)
%GDNMF_REFERENCE_GROUPS Sparse averages for observed-column gradient transport.
% Labels follow the model's canonical order (sorted observed sample index).
% Assign observations of a class cyclically, keeping group sizes within one.
% An empty plan selects the exact, unpooled kernel.
validateattributes(perClass,{'numeric'},{'scalar','integer','positive','finite'});
pool=[];
q=numel(labels);
if q<=perClass, return; end
validateattributes(labels,{'numeric'},{'real','vector','positive','integer','finite'});
ids=zeros(q,1); offset=0;
for k=1:max(labels)
    j=find(labels==k);
    if isempty(j), continue; end
    ids(j)=offset+1+mod(0:numel(j)-1,perClass);
    offset=offset+min(perClass,numel(j));
end
if offset==q, return; end
counts=accumarray(ids,1);
pool=struct('average',sparse((1:q)',ids,1./counts(ids),q,offset),'counts',counts);
end
