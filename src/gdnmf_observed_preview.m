function [D,used]=gdnmf_observed_preview(M,c,D,X,idx,Y,o)
%GDNMF_OBSERVED_PREVIEW Predict changes in chain gradients on labeled columns.
% Change only H(:,idx) at a virtual point. Gradients of every other
% sample are invariant, so the difference of two narrow backprops gives
% the full correction. Do not change the exact H derivative or loss.
used=false(1,3);
v=M.U'*c.B;
for l=1:numel(M.R)
    v=M.R{l}'*(v.*(2*c.ZR{l}(:,idx)));
end
v=v+M.V'*c.B;
if isfield(M,'center_observed')
    v=bsxfun(@minus,v,mean(v,1));
    v=bsxfun(@minus,v,mean(v,2));
end
P=M; P.H=M.H(:,idx);
v(P.H==0 & v>0)=0;
s=norm(v,'fro');
if ~isfinite(s) || s<=1e-20, return; end
local=1:numel(idx);
before=struct('F',{c.F},'ZL',{c.ZL},'A',c.A,'B',c.B,'E',c.E(:,idx),'loss',0);
before.G=cellfun(@(g)g(:,idx),c.G,'UniformOutput',false);
before.ZR=cellfun(@(g)g(:,idx),c.ZR,'UniformOutput',false);
P.H=max(0,P.H-(o.step*norm(P.H,'fro')/s)*v);
left=struct('predicted_left',true,'F',{c.F},'ZL',{c.ZL},'A',c.A);
x=X(:,idx);
[value,~,after]=gdnmf_objective(P,x,local,Y,o.alpha,left,true);
if ~isfinite(value), return; end
before.J=before.E*before.G{1}'; after.J=after.E*after.G{1}';
Q=D.S+c.F{1}'*(after.J-before.J);
if aligned(D.S,Q), D.S=Q; used(1)=true; end
if o.freeze_left && (o.freeze_right || isempty(M.R)), return; end
[~,b]=gdnmf_objective(P,x,local,Y,o.alpha,before,false,false,true,'chains');
[~,a]=gdnmf_objective(P,x,local,Y,o.alpha,after,false,false,true,'chains');
if ~o.freeze_left
    F=D.F+(a.F-b.F);
    [L,ok]=correct(D.L,a.L,b.L);
    if ok && aligned(D.F,F), D.F=F; D.L=L; used(2)=true; end
end
if ~o.freeze_right && ~isempty(M.R)
    [R,ok]=correct(D.R,a.R,b.R);
    if ok, D.R=R; used(3)=true; end
end
end

function [x,ok]=correct(x,a,b)
ok=true;
for i=1:numel(x)
    candidate=x{i}+(a{i}-b{i});
    if ~aligned(x{i},candidate), ok=false; return; end
    x{i}=candidate;
end
end

function ok=aligned(x,y)
s=dot(x(:),y(:)); ok=isfinite(s) && s>0;
end
