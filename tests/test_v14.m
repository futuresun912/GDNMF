function test_v14()
%TEST_V14 Verify prediction, gradient shortcut, paired starts and replay.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(519,'twister'); J=[1 8 12 4 5 15 20 27]; y=[1 3 2 1 2 2 1 3]; K=3;
X=rand(36,55)+.01; Z=X; Z(:,1:15)=0;
U=bsxfun(@rdivide,X,sqrt(sum(X.^2,1)));
for precision={'single','double'}
    for input={X,X',U,Z}
        A=input{1}; o=gdnmf_v14_config(A,K); o.precision=precision{1};
        b=gdnmf_v14_config(A,K,'parallel'); b.precision=o.precision;
        matched=gdnmf_v14_config(A,K,'matched'); matched.precision=o.precision;
        v=gdnmf_v13_config(A,K); v.precision=o.precision;
        initial=rng;
        a=gdnmf_pretrain(A,o); assert(~a.warm);
        same(a,gdnmf_pretrain(A,b));
        same(gdnmf_pretrain(A,matched),gdnmf_pretrain(A,v));
        if o.sketch_start
            assert(a.sketched);
            q=o; q.sketch_start=false;
            same(gdnmf_pretrain(A,o,[],a.G{1}),gdnmf_pretrain(A,q,[],a.G{1}));
        end
        [H,m]=gdnmf_paper(A,J,y,K,o,a);
        assert(all(isfinite(H(:))) && all(H(:)>=0) && all(diff(m.history(:,1))<=0));
        assert(all(m.history(2:end,1)<=m.encoder_loss) && all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(isequal(H,gdnmf_paper(A,fliplr(J),fliplr(y),K,o,a)));
        map=[3 1 2]; assert(isequal(H,gdnmf_paper(A,J,map(y),K,o,a)));
        [G,q]=gdnmf_paper(A,[],[],K,o,a);
        assert(~q.predicted && isequal(G,gdnmf_paper(A,[],[],K,b,a)));
        % Check the cheap H-only derivative against full backpropagation.
        Y=cast(full(sparse(y,1:numel(J),1,K,numel(J))),o.precision);
        [f,d]=gdnmf_objective(m.params,a.input,J,Y,o.alpha);
        [p,r]=gdnmf_objective(m.params,a.input,J,Y,o.alpha,[],false,false,true,'code');
        assert(f==p && isequal(d.H,r.H));
        assert(abs(f-m.history(end,1))<1e-5*max(f,1));
        [path,cache]=v11_common_steps(A,J,y,K,o,a);
        for mask=0:3
            q=o; q.tol=0; q.schedule=path;
            q.freeze_left=bitand(mask,1)>0; q.freeze_right=bitand(mask,2)>0;
            [~,r]=gdnmf_paper(A,J,y,K,q,a);
            z=cache{mask+1}.model;
            assert(isequal(r.steps,path) && isequal(r.params,z.params) && isequal(r.history,z.history));
            if q.freeze_left
                assert(isequal(r.params.F,a.F{2}) && isequal(r.params.L,a.L));
            end
            if q.freeze_right, assert(isequal(r.params.R,a.R)); end
        end
        assert(isequal(initial,rng));
    end
end
% One common small step isolates the influence of each transform on H.
for enable=[false true]
    o=gdnmf_v14_config(X,K); o.predict_chains=enable; o.max_iter=1; o.schedule=.0005;
    a=gdnmf_pretrain(X,o); moves=cell(1,3);
    for mask=0:2
        o.freeze_left=mask==1; o.freeze_right=mask==2;
        [moves{mask+1},m]=gdnmf_paper(X,J,y,K,o,a);
        assert(isequal(m.steps,o.schedule) && m.predicted==enable);
    end
    for i=2:3, assert(isequal(moves{1},moves{i})==~enable); end
end
o=gdnmf_v14_config(X',K); A=ones(size(X'));
a=gdnmf_pretrain(A,o); assert(~a.sketched);
o=gdnmf_v14_config(X',K,'contrast'); [H,m]=gdnmf_paper(X',J,y,K,o);
assert(~o.sketch_start && all(isfinite(H(:))) && all(diff(m.history(:,1))<=0));
o=gdnmf_v14_config(X',K);
for key={'sketch_start','predict_chains'}
    b=o; b.(key{1})=-1; failed=false;
    try, gdnmf_paper(A,J,y,K,b); catch, failed=true; end
    assert(failed);
end
fprintf('V14 passed sketch, H gradient, first-step coupling, invariance and replay checks.\n');
end

function same(a,b)
for key={'L','R','F','S','G','trace'}
    assert(isequal(a.(key{1}),b.(key{1})));
end
end
