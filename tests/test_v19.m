function test_v19()
%TEST_V19 Compare blocked proposals to a dense reference and check Eq. (10).
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1931,'twister');
for kind={'single','double'}
    p=kind{1};
    H=rand(7,535,p); E=randn(13,535,p); J=1:11:535;
    V=randn(7,numel(J),p);
    for A={E,zeros(size(E),p)}
        R=A{1};
        actual=gdnmf_balanced_transfer(H,R,J,V,[16 4]);
        streamed=gdnmf_balanced_transfer(H,R,J,V,[16 4],0);
        assert(isequal(actual,streamed));
        X=normalize(double(H)); Z=normalize(double(R));
        W=exp(16*(X(:,J)'*X)+4*(Z(:,J)'*Z));
        W=bsxfun(@rdivide,W,sum(W,1));
        W=bsxfun(@rdivide,W,sum(W,2));
        W=bsxfun(@rdivide,W,sum(W,1));
        expected=bsxfun(@minus,double(V),mean(double(V),1))*W;
        assert(norm(double(actual)-expected,'fro')<=200*eps(p)*max(1,norm(expected,'fro')));
    end
    X=rand(28,70,p); B=X; B(:,1:16)=0;
    J=[2 4 7 11 14 19 23 24 26 27]; L=[1 1 3 3 2 1 2 3 1 2];
    for data={X,B,X'}
        A=data{1}; o=gdnmf_options(A,3); o.precision=p;
        a=gdnmf_pretrain(A,o); assert(~a.warm);
        ref=gdnmf_v17_config(A,3); ref.precision=p;
        before=rng;
        [h,m]=gdnmf_paper(A,{[],J,J+1},{[],L,fliplr(L)},3,o,a);
        assert(isequal(h{1},gdnmf_paper(A,[],[],3,ref,a)));
        if size(A,1)>size(A,2), assert(isequal(o,ref)); end
        assert(isequal(h{2},gdnmf_paper(A,J,4-L,3,o,a)));
        assert(isequal(h{2},gdnmf_paper(A,fliplr(J),fliplr(L),3,o,a)));
        assert(isequal(h{3},gdnmf_paper(A,J+1,fliplr(L),3,o,a)));
        z=m{2}; Y=cast(full(sparse(L,1:numel(J),1,3,numel(J))),p);
        loss=gdnmf_objective(z.params,A,J,Y,o.alpha);
        assert(abs(loss-z.history(end,1))<=128*eps(p)*max(1,loss));
        assert(all(z.encoder_loss<=z.history(1:end-1,1)) && all(z.history(2:end,1)<=z.encoder_loss));
        assert(isequal(before,rng));
        [steps,items]=v11_common_steps(A,J,L,3,o,a);
        for mask=0:3
            v=items{mask+1}.model;
            assert(isequal(steps,v.steps) && isequal(v.init,z.init));
            if bitand(mask,1), assert(isequal(v.params.F,a.F{2}) && isequal(v.params.L,a.L)); end
            if bitand(mask,2), assert(isequal(v.params.R,a.R)); end
        end
    end
end
% A small feature dimension need not bound the number of classes.
tiny=rand(4,24); opts=gdnmf_options(tiny,5);
[h,m]=gdnmf_paper(tiny,1:5,1:5,5,opts);
assert(size(h,1)<5 && size(m.params.V,1)==5 && all(isfinite(h(:))));
for bad={@()gdnmf_options(zeros(4,24),3),@()gdnmf_options(tiny,25), ...
        @()gdnmf_balanced_transfer(tiny,tiny,[3 3],ones(4,2),[12 4])}
    failed=false;
    try, bad{1}(); catch, failed=true; end
    assert(failed,'Invalid public inputs silently accepted.');
end
o=gdnmf_options(X,3);
for change={{'balance_transport',1},{'response_gain',2},{'predict_radius',.5},{'residual_view','code'}}
    b=o; b.(change{1}{1})=change{1}{2}; failed=false;
    try, gdnmf_paper(X,J,L,3,b); catch, failed=true; end
    assert(failed,'Incompatible setting silently accepted.');
end
fprintf('V19 passed dense, streaming, mask, label, loss and matched-step tests.\n');
end

function A=normalize(A)
A=bsxfun(@minus,A,mean(A,2));
A=bsxfun(@rdivide,A,max(sqrt(sum(A.^2,1)),1e-8));
end
