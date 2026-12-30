function test_compact()
%TEST_COMPACT Check loss reduction and rejected encoder trials.
state=rng; guard=onCleanup(@() rng(state)); %#ok<NASGU>
rng(810,'twister');
for precision={'single','double'}
    X=rand(183,401,precision{1}); K=6; J=1:10:401; y=randi(K,size(J));
    o=gdnmf_v6_config('fast'); o.precision=precision{1}; o.pre_iter=2;
    a=gdnmf_pretrain(X,o);
    for branch={'both','shallow','deep'}
        o.branch=branch{1};
        [G,b]=gdnmf_paper(X,J,y,K,o,a);
        v=o; v.compact=true;
        [H,m]=gdnmf_paper(X,J,y,K,v,a);
        assert(isequal(H,G) && isequal(m.G1,b.G1));
        assert(all(abs(m.history(:)-b.history(:))<=1e-10*max(1,b.history(:))));
        assert(all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(all(m.history(2:end,1)<=m.encoder_loss));
    end
    % An infeasible first trial sequence must still return the old G1.
    v.branch='both'; v.step=1e12;
    [H,m]=gdnmf_paper(X,[],[],K,v,a);
    assert(strcmp(m.stop,'line_search') && isequal(H,a.G{2}));
    v.max_iter=0;
    [G,b]=gdnmf_paper(X,[],[],K,v,a);
    assert(isequal(H,G) && isequal(m.G1,b.G1) && isequal(m.history,b.history));
end
fprintf('Compact loss and rejected-trial tests passed.\n');
end
