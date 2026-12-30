function test_v8()
%TEST_V8 Cold starts, reconstruction accounting and controlled updates.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(894,'twister'); X=.01+rand(36,55); X(:,5)=0;
J=[21 3 2 16 17 9 10 44]; labels=[4 2 1 1 1 2 2 4]; K=4;
s=X; s(s<.5)=0;
v=gdnmf_v8_config(s,K);
assert(v.damping==3 && ~v.root_warmup && ~v.split_steps);
v=gdnmf_v8_config(X,K);
assert(v.damping==.1 && v.root_warmup && ~v.split_steps);
reject(@()gdnmf_v8_config(X,K,'unknown'));
bad=v; bad.damping=0; reject(@()gdnmf_pretrain(X,bad));
bad=v; bad.damping=NaN; reject(@()gdnmf_pretrain(X,bad));
bad=v; bad.momentum=.1; reject(@()gdnmf_pretrain(X,bad));
bad=rmfield(v,'damping'); reject(@()gdnmf_pretrain(X,bad));
bad=v; bad.split_steps=true; bad.safeguard=false;
reject(@()gdnmf_paper(X,J,labels,K,bad));
for prec={'single','double'}
    for profile={'joint','split','raw'}
        o=gdnmf_v8_config(X,K,profile{1}); o.precision=prec{1}; o.tol=0;
        before=rng; a=gdnmf_pretrain(X,o);
        assert(isequal(a,gdnmf_pretrain(X,o)) && isequal(before,rng) && ~a.warm);
        assert(isequal(a.S,eye(size(a.S),o.precision)));
        assert(isempty(a.trace{2}) && ~isfield(o,'whitening'));
        for i=[1 3 4]
            assert(~isempty(a.trace{i}) && all(diff(a.trace{i})<=0));
        end
        if o.root_warmup
            assert(all(diff(a.warmup_trace)<=0) && a.trace{1}(end)<=a.linear_initial);
        else
            assert(~isfield(a,'warmup_trace'));
        end
        check_loss(a.input,a.F{1},a.G{1},a.trace{1});
        check_loss(sqrt(a.F{1}),a.F{2},a.L{1},a.trace{3});
        check_loss(sqrt(a.G{1}),a.R{1},a.G{2},a.trace{4});
        [H,full]=gdnmf_paper(X,J,labels,K,o,a);
        [R,again]=gdnmf_paper(X,J,labels,K,o);
        assert(isequal(R,H) && isequal(full.history,again.history));
        assert(all(isfinite(H(:))) && all(H(:)>=0) && all(full.init(:,5)==0));
        lengths=sqrt(sum(full.init.^2,1)); lengths=lengths(lengths>0);
        assert(max(lengths)-min(lengths)<64*eps(o.precision)*max(lengths));
        assert(isequal(before,rng));
        for mask=0:3
            b=o; b.freeze_left=bitand(mask,1)>0; b.freeze_right=bitand(mask,2)>0;
            [~,m]=gdnmf_paper(X,J,labels,K,b,a);
            assert(isequal(full.init,m.init) && isequal(full.history(1,:),m.history(1,:)));
            assert(isequal(m.params.F,a.F{2})==b.freeze_left);
            assert(isequal(m.params.L,a.L)==b.freeze_left);
            assert(isequal(m.params.R,a.R)==b.freeze_right);
            check_descent(m);
            q=v8_reset_diagnostic(X,J,labels,K,a,m);
            assert(q(1,3)==q(2,3) && q(3,3)==q(4,3));
            if b.freeze_left, assert(isequal(q(1,:),q(2,:))); end
            if b.freeze_right, assert(isequal(q(1,:),q(3,:))); end
            if mask==3 && o.split_steps
                b.split_steps=false;
                [~,same]=gdnmf_paper(X,J,labels,K,b,a);
                assert(isequal(m.history,same.history) && isequal(m.params.H,same.params.H));
            end
        end
        [~,m]=gdnmf_paper(X,[],[],K,o,a);
        q=v8_reset_diagnostic(X,[],[],K,a,m);
        assert(all(q(:,3)==0)); check_descent(m);
        [~,d,c]=gdnmf_objective(m.params,a.input,[],zeros(0,0,o.precision),0);
        for part={'chains','shared'}
            [~,u]=gdnmf_objective(m.params,a.input,[],[],0,c,false,false,true,part{1});
            if strcmp(part{1},'chains')
                assert(isequal(u.F,d.F) && isequal(u.L,d.L) && isequal(u.R,d.R));
            else
                assert(isequal(u.H,d.H) && isequal(u.S,d.S));
            end
        end
        for branch={'shallow','deep'}
            b=o; b.branch=branch{1}; [~,m]=gdnmf_paper(X,J,labels,K,b,a);
            check_descent(m);
        end
        for shape=[1 2;2 1;1 1]'
            b=o; b.left=shape(1); b.right=shape(2);
            [~,m]=gdnmf_paper(X,J,labels,K,b,a); check_descent(m);
        end
        b=o; b.max_iter=0; [R,m]=gdnmf_paper(X,J,labels,K,b,a);
        assert(isequal(R,m.init) && isempty(m.steps));
        b=o; b.balance_start=false; [~,m]=gdnmf_paper(X,J,labels,K,b,a);
        assert(isequal(m.init,a.G{2}));
        reject(@()gdnmf_paper(X(:,end:-1:1),J,labels,K,o,a));
    end
end
fprintf('V8 tests passed for damped random starts, both step orders and two-sided controls.\n');
end

function check_descent(m)
assert(all(isfinite(m.history(:))) && all(m.encoder_loss<=m.history(1:end-1,1)));
assert(all(m.history(2:end,1)<=m.encoder_loss));
if m.opts.split_steps
    assert(all(m.chain_loss<=m.history(1:end-1,1)) && all(m.encoder_loss<=m.chain_loss));
end
end

function check_loss(A,W,H,trace)
loss=norm(double(A)-double(W)*double(H),'fro')^2;
assert(abs(loss-trace(end))<=500*eps(class(A))*max(1,norm(double(A),'fro')^2));
end

function reject(f)
before=rng; failed=false;
try, f(); catch, failed=true; end
assert(failed && isequal(before,rng));
end
