function test_v17()
%TEST_V17 Check the first-step information path, frozen blocks and batch scope.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1731,'twister');
X=rand(32,64)+.01; T=X; T(:,1:18)=0;
J=[1 3 8 12 15 17 18 19 20 21 23 27]; L=repmat(1:3,1,4);
shuffled=L; shuffled([1 5])=shuffled([5 1]);
for precision={'single','double'}
    for sample={X,X',T}
        A=sample{1}; o=gdnmf_v17_config(A,3); o.precision=precision{1};
        a=gdnmf_pretrain(A,o); assert(~a.warm);
        old=gdnmf_v16_config(A,3); old.precision=o.precision;
        u=gdnmf_paper(A,[],[],3,old,a);
        before=rng;
        [H,m]=gdnmf_paper(A,J,L,3,o,a);
        assert(isequal(before,rng) && all(isfinite(H(:))) && all(H(:)>=0));
        assert(isequal(u,gdnmf_paper(A,[],[],3,o,a)));
        assert(isequal(H,gdnmf_paper(A,J,4-L,3,o,a)));
        assert(isequal(H,gdnmf_paper(A,fliplr(J),fliplr(L),3,o,a)));
        scheduled=o; scheduled.schedule=m.steps;
        assert(isequal(H,gdnmf_paper(A,J,L,3,scheduled,a)));
        [steps,items]=v11_common_steps(A,J,L,3,o,a);
        for j=1:4
            z=items{j}.model;
            assert(isequal(steps,z.steps) && z.history(1,1)==m.history(1,1));
            assert(all(z.encoder_loss<=z.history(1:end-1,1)) && all(z.history(2:end,1)<=z.encoder_loss));
            if bitand(j-1,1)
                assert(~z.preview_blocks(2) && isequal(z.params.F,a.F{2}) && isequal(z.params.L,a.L));
            end
            if bitand(j-1,2)
                assert(~z.preview_blocks(3) && isequal(z.params.R,a.R));
            end
        end
        masks={[],J,J+1,J,J(1)}; values={[],shuffled,fliplr(L),L,L(1)};
        [batch,models]=gdnmf_paper(A,masks,values,3,o,a);
        for j=1:numel(masks)
            [b,q]=gdnmf_paper(A,masks{j},values{j},3,o,a);
            assert(isequal(batch{j},b) && isequaln(models{j},q));
        end
        assert(isequal(batch{4},H));
        for name={'raw','oneway','control','refresh'}
            w=gdnmf_v17_config(A,3,name{1}); w.precision=o.precision;
            [~,q]=gdnmf_paper(A,J,L,3,w,a);
            assert(q.history(1,1)==m.history(1,1) && all(diff(q.history(:,1))<=0));
            if strcmp(name{1},'oneway'), assert(~q.predicted); end
        end
        % Eq. (10) and its gradients are independent of direction metadata.
        Y=cast(full(sparse(L,1:numel(J),1,3,numel(J))),o.precision);
        [v,d]=gdnmf_objective(m.params,cast(A,o.precision),J,Y,o.alpha);
        [f,g]=gdnmf_objective(rmfield(m.params,'center_observed'),cast(A,o.precision),J,Y,o.alpha);
        assert(f==v && isequal(d.H,g.H) && isequal(d.F,g.F) && isequal(d.R,g.R));
    end
    % Hold the actual step constant. Permuting sample-to-label assignments
    % must affect the first left update only when H is previewed.
    for hasProbe=[false true]
        o=gdnmf_v17_config(X,3); o.precision=precision{1}; o.predict_code=hasProbe;
        o.max_iter=1; o.schedule=.001;
        a=gdnmf_pretrain(X,o);
        [~,p]=gdnmf_paper(X,J,L,3,o,a);
        [~,q]=gdnmf_paper(X,J,shuffled,3,o,a);
        assert(isequal(p.steps,q.steps) && p.steps==o.schedule);
        assert(isequal(p.params.F,q.params.F)==~hasProbe);
        assert(isequal(p.params.L,q.params.L)==~hasProbe);
    end
end
for field={'center_observed','predict_code'}
    o=gdnmf_v17_config(X,3); o.(field{1})=1; failed=false;
    try, gdnmf_paper(X,J,L,3,o); catch, failed=true; end
    assert(failed);
end
fprintf('V17 passed first-step feedback, common paths, isolation and exact replay checks.\n');
end
