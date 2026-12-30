function test_v9()
%TEST_V9 Check the label gradient, preconditioning and matched controls.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(910,'twister'); K=4;
X=.05+rand(36,55); X(:,5)=0;
J=[21 3 2 16 17 9 10 44]; y=[4 2 1 1 1 2 2 4];
v=gdnmf_v9_config(X',K);
assert(v.decay_rate==.7 && v.damping==1 && v.right_iter==8);
s=X; s(s<.5)=0;
v=gdnmf_v9_config(s,K);
assert(v.damping==3 && ~v.root_warmup);
s=bsxfun(@rdivide,X+.1,sqrt(sum((X+.1).^2,1)));
v=gdnmf_v9_config(s,K);
assert(v.scale_warmup && v.damping==.3);
a=gdnmf_pretrain(s,v);
assert(~a.warm && all(diff(a.warmup_trace)<=0) && a.trace{1}(1)<=a.linear_initial);
reject(@()gdnmf_v9_config(X,K,'other'));
b=v; b.root_warmup=false; reject(@()gdnmf_pretrain(s,b));
b=v; b.head_steps=0; reject(@()gdnmf_paper(X,J,y,K,b));
b=v; b.split_steps=true; reject(@()gdnmf_paper(X,J,y,K,b));
for prec={'single','double'}
    o=gdnmf_v9_config(X,K,'matched'); o.precision=prec{1}; o.tol=0;
    v=gdnmf_v8_config(X,K); v.precision=o.precision;
    before=rng; a=gdnmf_pretrain(X,o); z=gdnmf_pretrain(X,v);
    assert(isequal(rmfield(a,'opts'),rmfield(z,'opts')) && ~a.warm);
    [H,m]=gdnmf_paper(X,J,y,K,o,a);
    [~,legacy]=gdnmf_paper(X,J,y,K,v,z);
    assert(isequal(m.init,legacy.init) && isequal(legacy.history(1,:),m.history(1,:)));
    assert(isequal(H,gdnmf_paper(X,fliplr(J),fliplr(y),K,o)));
    swap=[4 1 2 3];
    [R,f]=gdnmf_paper(X,J,swap(y),K,o,a);
    assert(isequal(H,R) && isequal(m.history,f.history));
    [~,raw]=gdnmf_predict(m); [~,other]=gdnmf_predict(f);
    assert(isequal(raw,other(swap,:)));
    for mask=0:3
        b=o; b.freeze_left=bitand(mask,1)>0; b.freeze_right=bitand(mask,2)>0;
        [R,u]=gdnmf_paper(X,J,y,K,b,a);
        check(u,R);
        assert(isequal(m.history(1,:),u.history(1,:)));
        assert(isequal(a.F{2},u.params.F)==b.freeze_left);
        assert(isequal(a.L,u.params.L)==b.freeze_left);
        assert(isequal(a.R,u.params.R)==b.freeze_right);
        % A public full derivative must include frozen parameters.
        verify(u,X,y,J,K);
    end
    for name={'shallow','deep','both'}
        b=o; b.branch=name{1};
        [R,u]=gdnmf_paper(X,J,y,K,b,a); check(u,R); verify(u,X,y,J,K);
        if ~strcmp(b.branch,'deep')
            [W,q]=gdnmf_polish_decoder(X,u);
            assert(all(W(:)>=0) && q.loss<=u.history(end,1)*(1+1e-10));
            M=u.params; M.W=W;
            Y=cast(full(sparse(y,1:numel(J),1,K,numel(J))),o.precision);
            loss=gdnmf_objective(M,cast(X,o.precision),J,Y,o.alpha);
            assert(abs(loss-q.loss)<1e-6*max(1,loss));
            reject(@()gdnmf_polish_decoder(X(:,end:-1:1),u));
        else
            reject(@()gdnmf_polish_decoder(X,u));
        end
        [R,u]=gdnmf_paper(X,[],[],K,b,a); check(u,R);
        assert(all(u.gradient_stats(:,2)==0) && all(u.history(:,3)==0));
    end
    b=o; b.max_iter=0;
    [R,u]=gdnmf_paper(X,J,y,K,b,a);
    assert(isequal(R,u.init) && isequal(size(u.gradient_stats),[0,3]));
    b.max_iter=2; b.step=1e14;
    [R,u]=gdnmf_paper(X,J,y,K,b,a);
    assert(strcmp(u.stop,'line_search') && isequal(R,u.init));
    assert(isequal(before,rng));
end
fprintf('V9 tests passed for label gradients, joint updates, guards and matched starts.\n');
end

function check(m,H)
assert(all(isfinite(H(:))) && all(H(:)>=0) && all(isfinite(m.gradient_stats(:))));
assert(size(m.gradient_stats,1)==numel(m.steps));
assert(all(m.encoder_loss<=m.history(1:end-1,1)));
assert(all(m.history(2:end,1)<=m.encoder_loss));
end

function verify(m,X,y,J,K)
% Check separately against the difference of two complete derivatives.
M=m.params; o=m.opts;
X=cast(X,o.precision); Y=cast(full(sparse(y,1:numel(J),1,K,numel(J))),o.precision);
[~,d,c]=gdnmf_objective(M,X,J,Y,o.alpha);
[~,r]=gdnmf_objective(M,X,J,Y,0);
[p,s]=gdnmf_code_direction(M,c,d.H,J);
tol=200*eps(o.precision)*max(norm(d.H,'fro'),1);
assert(abs(norm(r.H,'fro')-s(1))<tol && abs(norm(d.H-r.H,'fro')-s(2))<tol);
assert(dot(p(:),d.H(:))>=0);
if strcmp(M.branch,'both')
    assert(~isequal(d.F,M.F) && ~isequal(d.R,M.R));
end
end

function reject(f)
before=rng; failed=false;
try, f(); catch, failed=true; end
assert(failed && isequal(before,rng));
end
