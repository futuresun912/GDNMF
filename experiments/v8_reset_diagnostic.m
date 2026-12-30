function q=v8_reset_diagnostic(X,J,labels,K,a,m)
%V8_RESET_DIAGNOSTIC Restore pretrained parameters, leaving H and readouts fixed.
% This measures whether learned transformations are useful conditional on
% a given final solution. It does not replace a separately trained control.
% Columns: loss, reconstruction and supervision. Rows: fitted, initial
% left chain, initial right transforms, restore both. H never changes.
assert(strcmp(m.opts.branch,'both') && m.opts.left==2 && m.opts.right==2);
assert(isequal(cast(X,m.opts.precision),a.input));
assert(numel(J)==numel(labels) && numel(unique(J))==numel(J));
X=cast(X,m.opts.precision);
[J,perm]=sort(J(:)'); labels=labels(perm); labels=labels(:)';
if isempty(m.idx)
    J=[]; Y=zeros(0,0,m.opts.precision);
else
    assert(isequal(J,m.idx),'Use the original observed columns.');
    Y=cast(full(sparse(labels,1:numel(J),1,K,numel(J))),m.opts.precision);
end
q=zeros(4,3);
for f=0:3
    M=m.params;
    if bitand(f,1), M.F=a.F{2}; M.L=a.L; end
    if bitand(f,2), M.R=a.R; end
    [loss,~,c]=gdnmf_objective(M,X,J,Y,m.opts.alpha,[],true);
    q(f+1,:)=[loss c.reconstruction c.supervision];
end
assert(norm(q(1,:)-m.history(end,:))<1e-6*max(norm(q(1,:)),1));
end
