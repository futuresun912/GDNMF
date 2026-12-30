function o=gdnmf_v4_config(X,K,id)
%GDNMF_V4_CONFIG Options for compact prototypes and disjoint supervision.
if nargin<3, id=''; end
o=gdnmf_v3_config(X,K,id);
o.fast=strcmp(id,'O');
o.embedding='raw';
if any(strcmp(id,{'AR','P27'})), o.embedding='anchor'; end
if strcmp(id,'C'), o.embedding='compact'; end
o.separate=true;
o.exact_left=true;
end
