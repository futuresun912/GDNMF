function test_v18()
%TEST_V18 Check virtual gradients, response logits and solver invariants.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1831,'twister');
X=rand(32,64)+.01; T=X; T(:,1:18)=0;
J=[1 3 8 12 15 17 18 19 20 21 23 27]; L=repmat(1:3,1,4);
shuffled=L; shuffled([1 5])=shuffled([5 1]);
for precision={'single','double'}
    p=precision{1};
    check_preview(p);
    for sample={X,X',T}
        A=cast(sample{1},p); o=gdnmf_v18_config(A,3); o.precision=p;
        a=gdnmf_pretrain(A,o); assert(~a.warm);
        old=gdnmf_v17_config(A,3); old.precision=p;
        unsup=gdnmf_paper(A,[],[],3,old,a);
        masks={[],J,J+1,J,J(1)}; values={[],shuffled,fliplr(L),L,L(1)};
        before=rng;
        [batch,models]=gdnmf_paper(A,masks,values,3,o,a);
        assert(isequal(before,rng) && isequal(batch{1},unsup));
        for j=1:numel(masks)
            [H,m]=gdnmf_paper(A,masks{j},values{j},3,o,a);
            assert(isequal(batch{j},H) && isequaln(models{j},m));
            check_descent(m);
        end
        m=models{4}; H=batch{4};
        assert(isequal(H,gdnmf_paper(A,J,4-L,3,o,a)));
        assert(isequal(H,gdnmf_paper(A,fliplr(J),fliplr(L),3,o,a)));
        scheduled=o; scheduled.schedule=m.steps;
        assert(isequal(H,gdnmf_paper(A,J,L,3,scheduled,a)));
        % Rebuild the original loss without a cache or optimizer metadata.
        Y=cast(full(sparse(L,1:numel(J),1,3,numel(J))),p);
        [v,d]=gdnmf_objective(m.params,A,J,Y,o.alpha);
        core=rmfield(m.params,{'response_gain','center_observed'});
        [f,g]=gdnmf_objective(core,A,J,Y,o.alpha);
        assert(f==v && abs(f-m.history(end,1))<=128*eps(p)*max(1,f));
        for key={'H','S','F','L','R','U','V','W'}
            assert(isequal(d.(key{1}),g.(key{1})));
        end
        [steps,items]=v11_common_steps(A,J,L,3,o,a);
        for mask=0:3
            z=items{mask+1}.model; check_descent(z);
            assert(isequal(steps,z.steps) && z.history(1,1)==m.history(1,1));
            if bitand(mask,1)
                assert(~z.preview_blocks(2) && isequal(z.params.F,a.F{2}) && isequal(z.params.L,a.L));
            end
            if bitand(mask,2)
                assert(~z.preview_blocks(3) && isequal(z.params.R,a.R));
            end
        end
    end
    % At the same step, only the preview makes F depend on the labels.
    for profile={'joint','fast','coupled'}
        o=gdnmf_v18_config(X,3,profile{1}); o.precision=p;
        o.max_iter=1; o.schedule=.001;
        a=gdnmf_pretrain(X,o);
        [~,b]=gdnmf_paper(X,J,L,3,o,a);
        [~,z]=gdnmf_paper(X,J,shuffled,3,o,a);
        assert(b.steps==o.schedule && z.steps==o.schedule);
        assert(isequal(b.params.F,z.params.F)==~o.observed_preview);
        assert(isequal(b.params.L,z.params.L)==~o.observed_preview);
        assert(~isequal(b.params.H,z.params.H));
    end
end
o=gdnmf_v18_config(X,3);
for setting={{'response_gain',-1},{'response_gain',NaN},{'observed_preview',1}, ...
             {'predict_chains',true},{'predict_code',true},{'groups_per_class',2}}
    key=setting{1}; b=o; b.(key{1})=key{2}; failed=false;
    try, gdnmf_paper(X,J,L,3,b); catch, failed=true; end
    assert(failed);
end
fprintf('V18 passed full preview gradient, response, label, freeze, replay and batch tests.\n');
end

function check_descent(m)
h=m.history(:,1);
assert(all(isfinite(h)) && all(m.encoder_loss<=h(1:end-1)) && all(h(2:end)<=m.encoder_loss));
assert(all(isfinite(m.params.H(:))) && all(m.params.H(:)>=0));
end

function check_preview(p)
% Two maps per side and distinct widths catch transposes and stale layers.
draw=@(r,n)cast(rand(r,n)/sqrt(r),p);
X=draw(16,35); J=[3 7 15 17 21 25 26 29 32];
Y=cast(repmat(eye(3),1,3),p);
M.branch='both'; M.F=draw(16,3); M.L={draw(4,6),draw(3,4)};
M.H=draw(5,35); M.H(2,7)=0; M.R={draw(7,8),draw(8,5)};
M.W=draw(16,5); M.S=draw(6,7); M.U=draw(3,7); M.V=draw(3,5);
M.center_observed=true; M.response_gain=3;
o=gdnmf_v18_config(X,3); o.step=.01; o.response_gain=M.response_gain;
[~,D,c]=gdnmf_objective(M,X,J,Y,o.alpha,[],false,false,true);
[Q,used]=gdnmf_observed_preview(M,c,D,X,J,Y,o);
assert(all(used) && isequal(Q.H,D.H));
% Obtain the supervision-only direction by zeroing the reconstruction
% residual, then differentiate the full problem at the virtual point.
labels=c; labels.E(:)=0;
[~,g]=gdnmf_objective(M,X,J,Y,o.alpha,labels);
u=g.H(:,J); u=bsxfun(@minus,u,mean(u,1)); u=bsxfun(@minus,u,mean(u,2));
H=M.H(:,J); u(H==0 & u>0)=0;
P=M; P.H(:,J)=max(0,H-(o.step*norm(H,'fro')/norm(u,'fro'))*u);
[~,fullGrad]=gdnmf_objective(P,X,J,Y,o.alpha);
near(Q.S,fullGrad.S); near(Q.F,fullGrad.F);
for j=1:2
    near(Q.L{j},fullGrad.L{j}); near(Q.R{j},fullGrad.R{j});
end
labels.B(:)=0;
[noChange,used]=gdnmf_observed_preview(M,labels,D,X,J,Y,o);
assert(~any(used) && isequal(noChange,D));
% Check both feasible projections against explicit, uncompressed views.
o.step=.25; Q.F=ones(size(M.F),p); Q.R{1}=ones(size(M.R{1}),p);
Q.F(1:2:end)=-1; Q.R{1}(1:2:end)=-1;
dF=M.F-max(0,M.F-o.step*Q.F);
dR=M.R{1}-max(0,M.R{1}-o.step*Q.R{1});
left=unit(dF'*c.E); right=unit(dR'*((c.A'*c.E).*(2*c.ZR{1})));
views={sqrt(o.response_gain)*left,sqrt(o.response_gain)*right};
A=views{1}(:,J)'*views{1}; B=views{2}(:,J)'*views{2};
cache=gdnmf_response(M,c,Q,o,J);
near(cache,A+B);
o.freeze_left=true; near(gdnmf_response(M,c,Q,o,J),B);
o.freeze_right=true; assert(isempty(gdnmf_response(M,c,Q,o,J)));
o.freeze_left=false; near(gdnmf_response(M,c,Q,o,J),A);
% Exercise blocked signed logits even when unshifted exponentials overflow.
H=M.H; v=g.H(:,J); beta=150;
block=gdnmf_transfer(H,J,v,beta,8,[],0,[],true,views);
cached=gdnmf_transfer(H,J,v,beta,13,[],0,[],false,cache);
Z=bsxfun(@rdivide,H,sqrt(sum(H.^2,1)));
score=beta*(Z(:,J)'*Z)+cache;
w=exp(bsxfun(@minus,score,max(score,[],1)));
ref=bsxfun(@minus,v,mean(v,1))*bsxfun(@rdivide,w,sum(w,1));
near(block,ref); near(cached,ref);
end

function z=unit(z)
z=bsxfun(@minus,z,mean(z,2));
z=bsxfun(@rdivide,z,sqrt(sum(z.^2,1)));
end

function near(x,y)
assert(isequal(size(x),size(y)));
err=norm(double(x)-double(y),'fro')/max(1,norm(double(y),'fro'));
assert(err<512*eps(class(y)),'Relative error %.3g.',err);
end
