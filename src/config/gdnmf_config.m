function o=gdnmf_config(X,K,id)
%GDNMF_CONFIG Defaults, or fixed benchmark options when id is supplied.
if nargin<3, id=''; end
o=struct('geometry','cosine','neighbors',7,'rank',max(2*K,ceil(.09*min(size(X)))), ...
    'graph_seed',17,'guidance',2,'sharpness',1,'power',2,'diffusion',50, ...
    'restart',.03,'alpha',10,'seed',37,'precision','single','tol',1e-5, ...
    'left',2,'right',2,'branch','both','tie',false,'max_iter',6,'step',.02, ...
    'pre_iter',5,'width',2,'rate',.5);
switch id
case 'Y'
    o.neighbors=5; o.geometry='log'; o.guidance=1;
case 'O'
    o.neighbors=6; o.sharpness=4;
case 'C'
    o.neighbors=8; o.geometry='hellinger'; o.guidance=6; o.diffusion=25;
case 'AR'
    o.neighbors=5; o.geometry='residual'; o.sharpness=2; o.guidance=1;
case 'P27'
    o.neighbors=30; o.geometry='contrast';
case ''
otherwise
    error('Unknown benchmark code.');
end
o.rank=min(o.rank,size(X,2));
end
