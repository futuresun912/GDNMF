function test_v12()
%TEST_V12 Independent transport calculation, descent and replay tests.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(1201,'twister');
J=[2 7 5 4 21 30]; y=[1 2 1 3 3 4]; K=4;

% Explicit reference for small inputs, including zero columns and
% diagonal rescaling of the deep factors leaving A*G unchanged.
H=randn(5,33); H(:,4)=0; v=randn(5,numel(J));
A=rand(15,8); G=rand(8,33); G(:,21)=0;
B=bsxfun(@times,G,sqrt(sum(A.^2,1))');
Q=bsxfun(@rdivide,H,max(sqrt(sum(H.^2,1)),1e-8));
R=bsxfun(@rdivide,B,max(sqrt(sum(B.^2,1)),1e-8));
for w=[0 .25 1]
    kernel=(1-w)*Q'*Q+w*R'*R;
    phi=exp(8*kernel(J,:));
    P=bsxfun(@rdivide,phi,sum(phi,1));
    ref=bsxfun(@minus,v,mean(v,1))*P;
    for b=[1 7 256]
        actual=gdnmf_transfer(H,J,v,8,b,B,w);
        assert(norm(actual-ref,'fro')<1e-11);
    end
end
scale=1+rand(1,8);
other=bsxfun(@times,bsxfun(@rdivide,G,scale'),sqrt(sum(bsxfun(@times,A,scale).^2,1))');
assert(norm(B-other,'fro')<1e-12);
assert(isequal(gdnmf_transfer(H,J,v,8),gdnmf_transfer(H,J,v,8,256,B,0)));
reject(@()gdnmf_transfer(H,J,v,8,2,B,-1));
reject(@()gdnmf_transfer(H,J,v,8,2,B(:,1:7),.2));

% Repeated reference vectors must preserve their full multiplicities.
cl=[1 2 1 1 2 3];
groups=gdnmf_reference_groups(cl,1);
assert(isequal(groups.counts,[3;2;1]));
assert(isempty(gdnmf_reference_groups(cl,3)));
assert(isempty(gdnmf_reference_groups([],2)));
reject(@()gdnmf_reference_groups(cl,0));
for prec={'single','double'}
    T=cast(H,prec{1}); Z=cast(B,prec{1}); u=cast(v,prec{1});
    T(:,J)=T(:,cl); Z(:,J)=Z(:,cl);
    exact=gdnmf_transfer(T,J,u,10,4,Z,.25);
    approx=gdnmf_transfer(T,J,u,10,7,Z,.25,groups);
    assert(norm(exact-approx,'fro')<200*eps(prec{1}));
end
X=rand(36,51)+.05; sparseCase=X; sparseCase(:,1:16)=0;
even=bsxfun(@rdivide,X,sqrt(sum(X.^2,1)));
for precision={'single','double'}
    for item={X,sparseCase,even,X'}
        Z=item{1}; o=gdnmf_v12_config(Z,K); o.precision=precision{1};
        prev=gdnmf_v11_config(Z,K); prev.precision=precision{1};
        start=rng; a=gdnmf_pretrain(Z,o); old=gdnmf_pretrain(Z,prev);
        assert(~a.warm && isequal(a.F,old.F) && isequal(a.G,old.G));
        assert(isequal(a.L,old.L) && isequal(a.R,old.R) && isequal(a.S,old.S));
        [H,m]=gdnmf_paper(Z,J,y,K,o,a);
        [~,q]=gdnmf_paper(Z,J,y,K,prev,old);
        assert(isequal(q.init,m.init) && isequal(m.history(1,:),q.history(1,:)));
        assert(all(isfinite(H(:))) && all(H(:)>=0) && all(diff(m.history(:,1))<=0));
        assert(all(m.encoder_loss<=m.history(1:end-1,1)));
        assert(all(m.history(2:end,1)<=m.encoder_loss));
        assert(m.mixing(1)==o.transport(3));
        for t=2:numel(m.steps)
            rate=max(0,m.encoder_rec_gain(t-1))/m.steps(t-1);
            assert(m.mixing(t)==o.transport(3)*(1+min(3,o.transport(4)*rate)));
        end
        assert(isequal(H,gdnmf_paper(Z,fliplr(J),fliplr(y),K,o,a)));
        perm=[3 4 1 2];
        assert(isequal(H,gdnmf_paper(Z,J,perm(y),K,o,a)));
        assert(isequal(gdnmf_paper(Z,[],[],K,o,a),gdnmf_paper(Z,[],[],K,prev,old)));
        short=gdnmf_v12_config(Z,K,'short'); short.precision=o.precision;
        [~,r]=gdnmf_paper(Z,J,y,K,short,a);
        assert(isequal(r.history,m.history(1:size(r.history,1),:)));
        code=gdnmf_v12_config(Z,K,'code'); code.precision=o.precision;
        assert(code.transport(2)==0);
        bound=gdnmf_v12_config(Z,K,'bounded'); bound.precision=o.precision;
        assert(isequal(H,gdnmf_paper(Z,J,y,K,bound,a)));
        bound.groups_per_class=1;
        [G,r]=gdnmf_paper(Z,J,y,K,bound,a);
        assert(isequal(G,gdnmf_paper(Z,fliplr(J),fliplr(perm(y)),K,bound,a)));
        assert(r.references==K && all(diff(r.history(:,1))<=0));
        assert(isequal(r.init,m.init) && isequal(r.history(1,:),m.history(1,:)));
        for name={'shallow','deep'}
            b=o; b.branch=name{1};
            [~,r]=gdnmf_paper(Z,J,y,K,b,a);
            assert(all(diff(r.history(:,1))<=0));
        end
        assert(isequal(start,rng));
    end
end
o=gdnmf_v12_config(X,K); o.tol=0; a=gdnmf_pretrain(X,o);
o.schedule=v11_common_steps(X,J,y,K,o,a);
for mask=0:3
    o.freeze_left=bitand(mask,1)>0; o.freeze_right=bitand(mask,2)>0;
    [~,m]=gdnmf_paper(X,J,y,K,o,a);
    assert(isequal(m.steps,o.schedule));
    if o.freeze_left, assert(isequal(m.params.F,a.F{2}) && isequal(m.params.L,a.L)); end
    if o.freeze_right, assert(isequal(m.params.R,a.R)); end
end
reject(@()gdnmf_v12_config(X,K,'invalid'));
for bad={[1 2 3 4],[1 0 0 1],[0 .2 1 2],[1 .2 1 -1],[1 NaN 1 2],ones(2)}
    o.transport=bad{1};
    reject(@()gdnmf_paper(X,J,y,K,o,a));
end
fprintf('V12 passed transport, label invariance, descent, short and synchronized replay checks.\n');
end

function reject(f)
failed=false;
try, f(); catch, failed=true; end
assert(failed,'Expected invalid input to be rejected.');
end
