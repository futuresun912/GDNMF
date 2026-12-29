function v15_cross(folder,out,seeds)
%V15_CROSS COIL20. One accepted path across two directions x four masks.
% Start one fifth of the parameter norm from each iterate. If any fit
% needs a smaller step, shrink the common path and rerun affected fits.
% No clustering, labels outside J, or final test scores enter this loop.
if nargin<1, folder='data'; end
if nargin<2, out='cross'; end
if nargin<3, seeds=501:506; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,'O.mat')); X=s.X; y=s.y(:)'; K=max(y);
opts={gdnmf_v14_config(X,K,'parallel'),gdnmf_v15_config(X,K,'metric')};
gdnmf_cross_trials(X,y,K,opts,{'v14','v15'},'O',out,seeds,.2);
end
