function o=gdnmf_v3_config(X,K,id)
%GDNMF_V3_CONFIG Label-free dictionary options and optional benchmark presets.
if nargin<3, id=''; end
o=gdnmf_config(X,K,id);
o.map=o.geometry;
o=rmfield(o,{'neighbors','geometry','graph_seed','guidance','sharpness','diffusion','restart'});
o.dictionary_seed=29; o.banks=1; o.beta=4; o.lloyd=7; o.compress=false;
o.width=1; o.head_steps=2; o.pre_iter=4; o.rate=1;
o.balance=0; o.ridge=.1; o.power=2; o.kernel=2;
switch id
case 'O', o.map='mirror'; o.beta=6; o.balance=2;
case 'Y', o.map='logpca'; o.balance=.3;
case 'C', o.map='partial'; o.beta=8; o.compress=true; o.banks=3; o.lloyd=5; o.balance=2;
case 'AR', o.balance=.7;
case 'P27', o.balance=.4;
end
end
