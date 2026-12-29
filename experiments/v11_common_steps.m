function [schedule,replay,initial]=v11_common_steps(X,J,y,K,o,a)
%V11_COMMON_STEPS Hold accepted step sizes equal across all four freezes.
% With one output retain only step vectors. With two, return the last
% compatible fits in bit-mask order (left=1, right=2). Each fit is for
% these inputs and this call only. No evaluation labels enter here.
% A third output keeps the original unrestricted fit before freezes
% force any reductions. Return [] if ordinary tolerance would stop it.
assert(~o.freeze_left && ~o.freeze_right && ~isfield(o,'schedule'));
tol=o.tol; o.tol=0;
keep=nargout>1;
accepted=cell(1,4); replay=cell(1,4);
[accepted{1},replay{1}]=solve(X,J,y,K,o,a,keep);
schedule=accepted{1};
if nargout>2
    initial=replay{1};
    f=initial.model.history(:,1);
    if any((f(1:end-1)-f(2:end))./max(f(1:end-1),eps)<tol)
        initial=[];
    else
        initial.model.opts.tol=tol;
    end
end
% An accepted path determines the iterates, even after backtracking.
% Each pass fixes at least one more leading step. A final shrinking pass
% can leave some caches at a different last step, so check every entry.
for pass=1:o.max_iter
    previous=schedule;
    for mask=0:3
        if isequal(accepted{mask+1},previous), continue; end
        o.freeze_left=bitand(mask,1)>0;
        o.freeze_right=bitand(mask,2)>0;
        o.schedule=previous;
        [accepted{mask+1},replay{mask+1}]=solve(X,J,y,K,o,a,keep);
        schedule=min(schedule,accepted{mask+1});
    end
    if isequal(schedule,previous), break; end
end
if keep
    for mask=0:3
        if isequal(accepted{mask+1},schedule), continue; end
        o.freeze_left=bitand(mask,1)>0;
        o.freeze_right=bitand(mask,2)>0;
        o.schedule=schedule;
        [steps,replay{mask+1}]=solve(X,J,y,K,o,a,true);
        assert(isequal(steps,schedule),'Inconsistent final step schedule.');
    end
end
end

function [steps,r]=solve(X,J,y,K,o,a,keep)
r=[];
if keep, ts=cputime; timer=tic; end
[~,m]=gdnmf_paper(X,J,y,K,o,a);
if keep
    r=struct('time',toc(timer),'cpu',cputime-ts,'model',m);
end
steps=m.steps;
assert(numel(steps)==o.max_iter,'No jointly feasible replay.');
end
