function test_v13()
%TEST_V13 Full-budget V13 checks for arithmetic and matched freeze replays.
test_stream_fit();
test_transfer13();
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1314,'twister'); J=[1 8 12 4 5 15 20 27]; y=[1 3 2 1 2 2 1 3]; K=3;
X=rand(36,55)+.01; Z=X; Z(:,1:15)=0;
U=bsxfun(@rdivide,X,sqrt(sum(X.^2,1)));
for precision={'single','double'}
    for input={U,X,X',Z}
        A=input{1}; o=gdnmf_v13_config(A,K); o.precision=precision{1};
        direct=gdnmf_v13_config(A,K,'direct'); direct.precision=o.precision;
        initial=rng;
        a=gdnmf_pretrain(A,o); other=gdnmf_pretrain(A,direct);
        for key={'L','R','F','S','G'}
            assert(isequal(a.(key{1}),other.(key{1})));
        end
        for t=1:numel(a.trace)
            assert(all(isfinite(a.trace{t})) && all(diff(a.trace{t})<=0));
        end
        [H,m]=gdnmf_paper(A,J,y,K,o,a);
        [G,r]=gdnmf_paper(A,J,y,K,direct,other);
        % The reconstruction gain drives the next step. Compare trajectories
        % up to roundoff from Gram products and softmax normalization.
        assert(isequal(m.init,r.init) && norm(m.steps-r.steps)<=64*eps(o.precision));
        assert(norm(G-H,'fro')<=500*eps(o.precision)*max(norm(G,'fro'),1));
        assert(all(isfinite(H(:))) && all(H(:)>=0) && all(diff(m.history(:,1))<=0));
        assert(all(m.history(2:end,1)<=m.encoder_loss) && all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(isequal(H,gdnmf_paper(A,fliplr(J),fliplr(y),K,o,a)));
        map=[3 1 2];
        assert(isequal(H,gdnmf_paper(A,J,map(y),K,o,a)));
        b=o; b.predict_radius=0;
        assert(isequal(gdnmf_paper(A,[],[],K,o,a),gdnmf_paper(A,[],[],K,b,a)));
        if o.predict_radius>0
            assert(~isequal(H,gdnmf_paper(A,J,y,K,b,a)));
        end
        assert(isequal(initial,rng));
        % Compare every retained model with a fresh, forced replay.
        [path,cache]=v11_common_steps(A,J,y,K,o,a);
        assert(isequal(path,v11_common_steps(A,J,y,K,o,a)));
        for mask=0:3
            b=o; b.tol=0; b.schedule=path;
            b.freeze_left=bitand(mask,1)>0; b.freeze_right=bitand(mask,2)>0;
            [~,q]=gdnmf_paper(A,J,y,K,b,a);
            z=cache{mask+1}.model;
            assert(isequal(q.steps,path) && isequal(q.params,z.params));
            assert(isequal(q.history,z.history) && isequal(q.encoder_loss,z.encoder_loss));
        end
    end
end
o=gdnmf_v13_config(U,K);
[H,m,log]=gdnmf_restarts(U,J,y,K,o,3);
[value,winner]=min(log.losses);
assert(log.winner==winner && value==m.history(end,1));
b=o; b.seed=log.seeds(winner);
assert(isequal(H,gdnmf_paper(U,J,y,K,b)));
perm=[2 1 3];
assert(isequal(H,gdnmf_restarts(U,J,perm(y),K,o,3)));
o=b; A=U; a=gdnmf_pretrain(A,o);
for key={'predict_radius','stream_fit','stream_transfer'}
    b=o; b.(key{1})=-1;
    ok=false; try, gdnmf_paper(A,J,y,K,b,a); catch, ok=true; end
    assert(ok);
end
fprintf('V13 passed random-start, angular predictor, labels, descent and complete replay checks.\n');
end
