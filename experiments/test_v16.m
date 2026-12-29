function test_v16()
%TEST_V16 Independent reference algebra, invariance, slope and replay tests.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(7264,'twister');
for precision={'single','double'}
    kind=precision{1};
    Z=randn(7,275,kind); D=randn(5,275,kind); Z(:,11)=Z(:,10);
    for local=[false true]
        C=bsxfun(@minus,Z,mean(Z,2));
        C=bsxfun(@rdivide,C,sqrt(sum(C.^2,1)));
        W=C'*C;
        if local
            W=exp(20*W); W(1:size(W,1)+1:end)=0;
            W=bsxfun(@rdivide,W,sum(W,1));
        end
        U=D*W; expected=D+(.8*norm(D,'fro')/norm(U,'fro'))*U;
        value=gdnmf_filter_direction(D,Z,local,.8);
        assert(norm(expected-value,'fro')<200*eps(kind)*norm(expected,'fro'));
        assert(isequal(D,gdnmf_filter_direction(D,Z,local,0)));
        assert(isequal(D(:,1),gdnmf_filter_direction(D(:,1),Z(:,1),local,1)));
        assert(isequal(zeros(size(D),kind),gdnmf_filter_direction(zeros(size(D),kind),Z,local,1)));
        U=gdnmf_filter_direction(D,ones(size(Z),kind),local,1); assert(all(isfinite(U(:))));
    end
    [initial,weights]=gdnmf_filter_direction(D,Z,true,2);
    assert(isequal(initial,gdnmf_filter_direction(D,Z,true,2)));
    assert(all(diag(weights)==0) && all(abs(sum(weights,1)-1)<1000*eps(kind)));
    new=fliplr(D);
    held=gdnmf_filter_direction(new,Z,true,2,4096,weights);
    target=new*weights;
    target=new+(2*norm(new,'fro')/norm(target,'fro'))*target;
    assert(isequal(held,target));
    X=rand(24,49,kind)+.01; S=X; S(:,1:14)=0;
    K=3; J=[5 8 12 17 20]; L=[1 1 3 3 2];
    for data={X,X',S}
        A=data{1}; o=gdnmf_v16_config(A,K); o.precision=kind;
        old=gdnmf_v15_config(A,K); old.precision=kind;
        a=gdnmf_pretrain(A,o); b=gdnmf_pretrain(A,old);
        assert(isequal(a.G,b.G) && isequal(a.F,b.F) && ~a.warm);
        [H,m]=gdnmf_paper(A,J,L,K,o,a);
        direct=o; direct.reuse_pilot=false;
        [exact,q]=gdnmf_paper(A,J,L,K,direct,a);
        assert(isequal(H,exact) && isequaln(m.params,q.params) && isequal(m.history,q.history));
        direct.schedule=repmat(.5*direct.step,1,direct.max_iter);
        cached=direct; cached.reuse_pilot=true;
        assert(isequal(gdnmf_paper(A,J,L,K,cached,a),gdnmf_paper(A,J,L,K,direct,a)));
        assert(all(isfinite(H(:))) && all(H(:)>=0));
        assert(isequal(H,gdnmf_paper(A,fliplr(J),fliplr(L),K,o,a)));
        assert(isequal(H,gdnmf_paper(A,J,4-L,K,o,a)));
        [batch,models]=gdnmf_paper(A,{[],J},{[],L},K,o,a);
        assert(isequal(batch{1},gdnmf_paper(A,[],[],K,old,b)));
        assert(isequal(batch{2},H) && isequaln(m,models{2}));
        [path,items]=v11_common_steps(A,J,L,K,o,a);
        for k=1:4
            z=items{k}.model;
            assert(isequal(z.steps,path) && z.history(1,1)==m.history(1,1));
            assert(all(z.history(2:end,1)<=z.encoder_loss) && all(z.encoder_loss<=z.history(1:end-1,1)));
            if bitand(k-1,1), assert(isequal(z.params.F,a.F{2}) && isequal(z.params.L,a.L)); end
            if bitand(k-1,2), assert(isequal(z.params.R,a.R)); end
        end
        % Metadata for proposals must never alter the loss or its gradient.
        Y=cast(full(sparse(L,1:numel(J),1,K,numel(J))),kind);
        stripped=rmfield(m.params,{'filter_view','filter_gain','filter_limit'});
        [f,d]=gdnmf_objective(m.params,A,J,Y,o.alpha);
        [q,e]=gdnmf_objective(stripped,A,J,Y,o.alpha);
        assert(f==q && isequal(d.H,e.H) && isequal(d.L,e.L) && isequal(d.R,e.R));
        for p={'chain','filter','parallel','bounded','stationary'}
            w=gdnmf_v16_config(A,K,p{1}); w.precision=kind;
            [~,r]=gdnmf_paper(A,J,L,K,w,a);
            assert(all(diff(r.history(:,1))<=0) && r.history(1,1)==m.history(1,1));
            if isfield(w,'stationary')
                h=gdnmf_paper(A,{J,J},{fliplr(L),L},K,w,a);
                assert(isequal(h{2},r.params.H));
            end
        end
    end
end
% The large-n path must restore the caller's random stream.
A=rand(2,513,'single'); before=rng;
U=gdnmf_filter_direction(A,A,true,1,256);
assert(isequal(U,gdnmf_filter_direction(A,A,true,1,256)));
assert(isequal(gdnmf_filter_direction(A,A,true,1),gdnmf_filter_direction(A,A,true,1,513)));
assert(isequal(rng,before) && all(isfinite(U(:))));
fprintf('V16 passed kernel, label invariance, pretraining, replay and descent checks.\n');
end
