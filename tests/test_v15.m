function test_v15()
%TEST_V15 Recovery, residual similarity, batch parity and paired replays.
s=rng; guard=onCleanup(@()rng(s)); %#ok<NASGU>
rng(711,'twister');
X=rand(28,42)+.01; sparseX=X; sparseX(:,1:10)=0;
normalized=bsxfun(@rdivide,X,sqrt(sum(X.^2,1)));
J={[3 5 7 12 21],[],[2 8 20 25],[3 5 7 12 21]};
L={[1 1 3 3 2],[],[2 3 2 1],[2 2 3 3 1]};
K=3;
for kind={'single','double'}
    for entry={X,X',sparseX,normalized}
        A=entry{1}; o=gdnmf_v15_config(A,K); o.precision=kind{1};
        a=gdnmf_pretrain(A,o); assert(~a.warm);
        before=rng;
        [H,M]=gdnmf_paper(A,J,L,K,o,a);
        for j=1:numel(J)
            [h,m]=gdnmf_paper(A,J{j},L{j},K,o,a);
            assert(isequal(h,H{j}) && isequal(m.params,M{j}.params));
            assert(isequal(m.history,M{j}.history) && isequal(m.steps,M{j}.steps));
            assert(all(isfinite(h(:))) && all(h(:)>=0));
            assert(all(m.history(2:end,1)<=m.encoder_loss) && all(m.encoder_loss<=m.history(1:end-1,1)));
        end
        assert(isequal(H{1},H{4}) && isequal(before,rng));
        previous=gdnmf_v14_config(A,K,'parallel'); previous.precision=kind{1};
        assert(isequal(H{2},gdnmf_paper(A,[],[],K,previous,a)));
        assert(isequal(H{2},gdnmf_paper(A,false(1,size(A,2)),[],K,o,a)));
        assert(isequal(H{1},gdnmf_paper(A,fliplr(J{1}),fliplr(L{1}),K,o,a)));
        % A changed first fit cannot affect the later model.
        JJ={[],J{3}}; LL={[],L{3}};
        q=gdnmf_paper(A,JJ,LL,K,o);
        assert(isequal(q{2},H{3}) && isequal(q{1},H{2}));
        [path,replay]=v11_common_steps(A,J{1},L{1},K,o,a);
        for j=1:4
            z=replay{j}.model; assert(isequal(z.steps,path));
            if bitand(j-1,1), assert(isequal(z.params.F,a.F{2}) && isequal(z.params.L,a.L)); end
            if bitand(j-1,2), assert(isequal(z.params.R,a.R)); end
        end
    end
end
% The new view changes only the optimizer. Compare the original loss
% and analytic gradients against a model with no view metadata.
o=gdnmf_v15_config(sparseX,K); [~,m]=gdnmf_paper(sparseX,J{1},L{1},K,o);
A=single(sparseX); Y=full(sparse(L{1},1:numel(J{1}),1,K,numel(J{1}))); Y=single(Y);
[f,d,c]=gdnmf_objective(m.params,A,J{1},Y,o.alpha,[],false,false,true);
plain=rmfield(m.params,{'residual_view','residual_logit'});
[g,e]=gdnmf_objective(plain,A,J{1},Y,o.alpha,[],false,false,true);
assert(f==g && isequal(d.H,e.H) && isequal(d.S,e.S) && isequal(d.R,e.R) && isequal(d.L,e.L));
assert(isequal(c.basis_error,c.A'*c.E));
u=gdnmf_code_direction(m.params,c,d.H,J{1},o.transport);
v=gdnmf_code_direction(m.params,rmfield(c,'basis_error'),d.H,J{1},o.transport);
assert(isequal(u,v));
for key={'residual_logit','residual_view','recover_step'}
    b=o; b.(key{1})=-1; bad=false;
    try, gdnmf_paper(A,J{1},L{1},K,b); catch, bad=true; end
    assert(bad);
end
bad=false;
try, gdnmf_paper(A,J,L(1:3),K,o); catch, bad=true; end
assert(bad);
for profile={'restart','metric','tangent'}
    b=gdnmf_v15_config(A,K,profile{1});
    [~,m]=gdnmf_paper(A,J{1},L{1},K,b);
    assert(all(diff(m.history(:,1))<=0));
end
o=gdnmf_v15_config(A,K,'tangent'); a=gdnmf_pretrain(A,o);
[h,t]=gdnmf_paper(A,J,L,K,o,a);
for j=1:numel(J)
    [u,r]=gdnmf_paper(A,J{j},L{j},K,o,a);
    assert(isequal(u,h{j}) && isequal(r.history,t{j}.history));
end
[path,cache]=v11_common_steps(A,J{1},L{1},K,o,a);
for k=1:4, assert(isequal(cache{k}.model.steps,path)); end
fprintf('V15 passed batch isolation, exact replay, supervision and residual checks.\n');
end
