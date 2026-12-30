function v14_confirmation(id,folder,out,seeds)
%V14_CONFIRMATION Additional masks after comparing V14 profiles.
if nargin<2, folder='data'; end
if nargin<3, out='confirmation'; end
if nargin<4, seeds=451:453; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y(:)'; K=max(y);
gdnmf_paired_trials(id,X,y,K,gdnmf_v13_config(X,K),out,seeds,'control',{'unsup','semi'});
gdnmf_paired_trials(id,X,y,K,gdnmf_v14_config(X,K),out,seeds,'primary',{'unsup','semi','parallel'});
end
