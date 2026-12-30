function test_v6()
%TEST_V6 Invariance, loss checks and algebra of repeated MU sweeps.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
paper=gdnmf_v6_config(); fullopt=gdnmf_v6_config('full');
fast=gdnmf_v6_config('fast'); adaptive=gdnmf_v6_config('fast',ones(56,90),12);
assert(paper.max_iter==300 && fullopt.max_iter==8 && fast.max_iter==4);
assert(fast.readout_steps==2 && adaptive.decay_rate==.5);
rng(4847,'twister'); X=.01+rand(21,32); K=5; J=[18 2 3 4 5 20 30 7];
y=[1 5 2 2 2 1 5 2]; perm=[5 2 4 1 3]; order=[5:8 1:4];
for precision={'double','single'}
    o=gdnmf_v6_config(); o.precision=precision{1}; o.pre_iter=4;
    o.max_iter=5; o.tol=0; o.alpha=10; o.readout_steps=2;
    high=o; high.left=3; high.right=3;
    a=gdnmf_pretrain(X,high);
    configs={'both',2,2;'both',1,2;'both',2,1;'deep',2,2; ...
             'shallow',2,2;'both',3,2;'both',1,1};
    for j=1:size(configs,1)
        [o.branch,o.left,o.right]=deal(configs{j,:});
        before=rng;
        [H,m]=gdnmf_paper(X,J,y,K,o,a);
        [G,t]=gdnmf_paper(X,J(order),perm(y(order)),K,o,a);
        assert(isequal(rng,before) && isequal(H,G) && isequal(m.history,t.history));
        [~,u]=gdnmf_predict(m); [~,v]=gdnmf_predict(t);
        assert(isequal(u,v(perm,:)) && all(all(u([3 4],:)==0)));
        assert(numel(m.steps)>0 && all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(all(m.history(2:end,1)<=m.encoder_loss));
        assert(all(H(:)>=0) && all(isfinite(m.history(:))));
        % Independent check after undoing the label permutation.
        A=cast(X,o.precision); Y=cast(full(sparse(y,1:numel(y),1,K,numel(y))),o.precision);
        [f,g,c]=gdnmf_objective(m.params,A,J,Y,o.alpha);
        assert(abs(f-m.history(end,1))<=1e-6*max(f,1));
        M=m.params;
        [~,reduced]=gdnmf_objective(M,A,J,Y,o.alpha,c,false,false,true);
        assert(isempty(reduced.W) && isempty(reduced.U) && isempty(reduced.V));
        for k={'F','S','H','L','R'}, assert(isequal(g.(k{1}),reduced.(k{1}))); end
        [f2,~,~,b]=gdnmf_objective(M,A,J,Y,o.alpha,c,true,true);
        M.readout_steps=1;
        for it=1:2, [f1,~,~,M]=gdnmf_objective(M,A,J,Y,o.alpha,[],true,true); end
        assert(isequal(M.W,b.W) && isequal(M.U,b.U) && isequal(M.V,b.V));
        assert(f1==f2 && f2<=f+1e-5*max(1,f));
        z=o; z.alpha=0;
        [Hu,mu]=gdnmf_paper(X,J,y,K,z,a);
        [Hv,mv]=gdnmf_paper(X,[],[],K,o,a);
        assert(isequal(Hu,Hv) && isequal(mu.history,mv.history) && isempty(mu.idx));
    end
    o.left=2; o.right=2; o.max_iter=0;
    [H,m]=gdnmf_paper(X,J,y,K,o,a);
    assert(isequal(H,a.G{2}) && isempty(m.encoder_loss));
    b=o; b.readout_steps=0; invalid=false;
    try, gdnmf_paper(X,J,y,K,b,a); catch, invalid=true; end
    assert(invalid);
    % A unit branch fixes the denominator near one. The other branch
    % must stay subnormal in standard arithmetic or vanish with flushing.
    unit=ones(1,1,precision{1}); sub=realmin(precision{1})/2;
    small=struct('branch','both','F',unit,'H',unit,'S',unit,'W',sub, ...
        'U',unit,'V',sub,'L',{{}},'R',{{}});
    [~,~,~,plain]=gdnmf_objective(small,unit,1,unit,1,[],true,true);
    assert(plain.W<realmin(precision{1}) && plain.V<realmin(precision{1}));
    small.flush_readouts=true;
    [~,~,~,clean]=gdnmf_objective(small,unit,1,unit,1,[],true,true);
    assert(clean.W==0 && clean.V==0 && clean.U>0);
    small.U=sub; small.V=unit;
    [~,~,~,clean]=gdnmf_objective(small,unit,1,unit,1,[],true,true);
    assert(clean.U==0 && clean.V>0);
    o.max_iter=5; o.flush_readouts=true;
    [~,m]=gdnmf_paper(X,J,y,K,o,a);
    assert(m.params.flush_readouts && all(diff(m.history(:,1))<=0));
end
fprintf('V6 tests passed for two-stage descent, repeated MU, labels and 7 architectures.\n');
end
