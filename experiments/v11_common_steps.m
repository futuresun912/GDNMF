function schedule=v11_common_steps(X,J,y,K,o,a)
%V11_COMMON_STEPS Hold every accepted step equal across all four freezes.
% Start with the full model's accepted path. For each control, replay the
% current schedule with ordinary backtracking. After each pass the common
% feasible prefix grows by at least one step. No evaluation labels enter.
assert(~o.freeze_left && ~o.freeze_right && ~isfield(o,'schedule'));
o.tol=0;
[~,full]=gdnmf_paper(X,J,y,K,o,a);
schedule=full.steps;
assert(numel(schedule)==o.max_iter,'Full model stopped before the budget.');
% Identical accepted steps imply identical iterates from the fixed cache,
% even if the earlier proposal was backtracked. Store only step vectors,
% not the (much larger) trained models or latent codes.
accepted=cell(1,4);
accepted{1}=schedule;
for pass=1:o.max_iter
    previous=schedule;
    for mask=0:3
        if isequal(accepted{mask+1},previous), continue; end
        o.freeze_left=bitand(mask,1)>0;
        o.freeze_right=bitand(mask,2)>0;
        o.schedule=previous;
        [~,m]=gdnmf_paper(X,J,y,K,o,a);
        assert(numel(m.steps)==o.max_iter,'No jointly feasible replay.');
        accepted{mask+1}=m.steps;
        schedule=min(schedule,m.steps);
    end
    if isequal(schedule,previous), return; end
end
% The evaluation pass additionally checks every accepted step.
end
