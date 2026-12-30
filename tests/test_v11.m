function test_v11()
%TEST_V11 V10 parity, scheduled steps and joint descent for all regimes.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1101,'twister'); K=4; J=[10 4 2 28 17 9 6]; labels=[1 3 4 4 1 3 3];
A=.05+rand(36,57); B=A; B(:,1:20)=0;
C=bsxfun(@rdivide,A,sqrt(sum(A.^2,1)));
reject(@()gdnmf_v11_config(A,K,'unknown'));
for prec={'single','double'}
    for X={A,B,C,A'}
        X=X{1};
        old=gdnmf_v10_config(X,K); old.precision=prec{1};
        o=gdnmf_v11_config(X,K); o.precision=prec{1};
        equal=gdnmf_v11_config(X,K,'uniform');
        w=[1 2 2 3];
        assert(abs(sum(o.radii(w).^2)-sum(equal.radii(w).^2))<1e-12);
        assert(o.row_tangent==(size(X,1)>size(X,2)));
        saved=rng; a=gdnmf_pretrain(X,o); z=gdnmf_pretrain(X,old);
        assert(~a.warm && isequal(a.G,z.G) && isequal(a.F,z.F));
        assert(isequal(a.L,z.L) && isequal(a.R,z.R));
        [H0,u]=gdnmf_paper(X,[],[],K,o,a);
        [G0,v]=gdnmf_paper(X,[],[],K,old,z);
        assert(isequal(H0,G0) && isequal(u.history,v.history));
        [H,m]=gdnmf_paper(X,J,labels,K,o,a);
        assert(isequal(m.init,u.init) && all(H(:)>=0) && all(isfinite(H(:))));
        assert(isequal(H,gdnmf_paper(X,fliplr(J),fliplr(labels),K,o,a)));
        swap=[2 4 1 3];
        assert(isequal(H,gdnmf_paper(X,J,swap(labels),K,o,a)));
        assert(isequal(saved,rng));
        assert(all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(all(m.history(2:end,1)<=m.encoder_loss));
        assert(all(isfinite(m.encoder_rec_gain)) && all(m.encoder_rec_gain<=1));
        for t=2:numel(m.steps)
            proposal=min(o.step_cap,m.steps(t-1)*(1+o.rec_growth*max(0,m.encoder_rec_gain(t-1))));
            assert(abs(log2(proposal/m.steps(t))-round(log2(proposal/m.steps(t))))<1e-10);
        end
        if size(X,2)==57 && ~isfield(o,'transfer_scale')
            b=o; b.tol=0; b.schedule=v11_common_steps(X,J,labels,K,b,a);
            for mask=0:3
                b.freeze_left=bitand(mask,1)>0;
                b.freeze_right=bitand(mask,2)>0;
                [~,q]=gdnmf_paper(X,J,labels,K,b,a);
                assert(isequal(q.steps,b.schedule) && isequal(q.history(1,:),m.history(1,:)));
                if b.freeze_left, assert(isequal(q.params.F,a.F{2}) && isequal(q.params.L,a.L)); end
                if b.freeze_right, assert(isequal(q.params.R,a.R)); end
            end
        end
        for name={'step_cap','radii','rec_growth','row_tangent','schedule'}
            b=o; b.(name{1})=-1;
            reject(@()gdnmf_paper(X,J,labels,K,b,a));
        end
        b=o; b.gram_checks=3; reject(@()gdnmf_pretrain(X,b));
        b=o; b.max_iter=0;
        [u,q]=gdnmf_paper(X,J,labels,K,b,a);
        assert(isempty(q.encoder_rec_gain) && isequal(u,m.init));
    end
end
fprintf('V11 passed paired initializations, replay, descent and freeze checks.\n');
end

function reject(f)
failed=false;
try, f(); catch, failed=true; end
assert(failed,'Expected rejection.');
end
