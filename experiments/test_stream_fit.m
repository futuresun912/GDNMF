function test_stream_fit
%TEST_STREAM_FIT Compare analytic HALS trial scoring and direct residuals.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(98,'twister');
for prec={'single','double'}
    X=rand(55,121,prec{1}); j=1:8:121; labels=mod(j,3)+1;
    Y=cast(full(sparse(labels,1:numel(j),1,3,numel(j))),prec{1});
    o=gdnmf_v12_config(X,3); o.precision=prec{1};
    a=gdnmf_pretrain(X,o); [H,m]=gdnmf_paper(X,j,labels,3,o,a);
    M=m.params;
    [f,~,c]=gdnmf_objective(M,X,j,Y,o.alpha,[],true);
    [trial,~,t]=gdnmf_objective(M,X,j,Y,o.alpha,[],true,false,false,'trial');
    assert(isempty(t.E) && isfield(t,'margin') && abs(trial-f)<=t.margin);
    [resolved,~,r]=gdnmf_objective(M,X,j,Y,o.alpha,t,true,false,false,'resolve');
    assert(isequal(r.E,c.E) && resolved==f);
    [q1,~,r1,n1]=gdnmf_objective(M,X,j,Y,o.alpha,c,true,true);
    [q2,~,r2,n2]=gdnmf_objective(M,X,j,Y,o.alpha,t,true,true);
    assert(q1==q2 && isequal(n1,n2) && isequal(r1.E,r2.E));
    o.stream_fit=true;
    [Hs,ms]=gdnmf_paper(X,j,labels,3,o,a);
    tol=100*eps(prec{1});
    assert(norm(Hs-H,'fro')<=tol*norm(H,'fro'));
    assert(all(diff(ms.history(:,1))<=0));
    % Exact reconstruction is a cancellation case. Use direct residuals.
    M.S(:)=0; X=M.W*M.H;
    [~,~,r]=gdnmf_objective(M,X,j,Y,o.alpha,[],true,false,false,'trial');
    assert(~isempty(r.E) && ~isfield(r,'margin') && r.reconstruction==0);
end
fprintf('HALS trial checks passed for explicit fallback, cache reuse and both precisions.\n');
end
