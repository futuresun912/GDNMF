function test_paper()
%TEST_PAPER Compare the paper path to explicit layer and readout updates.
% All data are generated locally. Run from the repository root.
initial=rng; restore=onCleanup(@()rng(initial)); %#ok<NASGU>
rng(1947,'twister');
X=.05+rand(31,19); K=4;
J=[18 3 6 14 1 9]; labels=[4 2 2 4 4 2]; % classes 1 and 3 absent
mask=false(1,size(X,2)); mask(J)=true; [ordered,p]=sort(J);
state=rng;
for precision={'double','single'}
    o=gdnmf_paper_config(); o.precision=precision{1};
    o.seed=34; o.decay_rate=.4; o.pre_iter=1; o.pre_tol=0;
    o.max_iter=5; o.tol=0; o.alpha=10;
    A=cast(X,o.precision);
    Y=cast(full(sparse(labels,1:numel(J),1,K,numel(J))),o.precision);
    a=gdnmf_pretrain(X,o);
    assert(isequal(rng,state) && ~a.warm && isequal(a.width,[8 4]));
    verify_pretraining(A,o,a);
    verify_readouts(A,a,J,Y,o.alpha);
    verify_sweep(A,a,J,labels,Y,o);
    b=o; b.left=5; b.right=5; b.pre_iter=6;
    deep=gdnmf_pretrain(A,b);
    assert(isequal(deep.width,[8 4 2 1 1])); % do not floor at K
    for j=1:5
        assert(isequal(size(deep.F{j}),[size(A,1) deep.width(j)]));
        assert(isequal(size(deep.G{j}),[deep.width(j) size(A,2)]));
    end
    for j=1:numel(deep.trace)
        v=deep.trace{j};
        assert(numel(v)==b.pre_iter && all(isfinite(v)) && all(v>=0));
        assert(all(diff(v)<=100*eps(o.precision)*max(1,v(1))));
    end
    % A supplied warm start can only change the last coefficient problem.
    w=gdnmf_pretrain(X,o,ones(4,size(A,2)));
    assert(w.warm && isequal(a.F,w.F) && isequal(a.S,w.S));
    assert(isequal(a.G{1},w.G{1}) && ~isequal(a.G{2},w.G{2}));
    assert(isequal(rng,state));
    o.pre_iter=5;
    cases={'both',2,2; 'both',1,1; 'both',1,2; 'both',2,1; ...
           'both',3,2; 'deep',2,2; 'shallow',2,2};
    for j=1:size(cases,1)
        b=o; b.branch=cases{j,1}; b.left=cases{j,2}; b.right=cases{j,3};
        cache=gdnmf_pretrain(X,b);
        [H,m]=gdnmf_paper(X,J,labels,K,b,cache);
        [ref,fresh]=gdnmf_paper(X,J(:),labels(:),K,b);
        assert(isequal(rng,state) && isequal(ref,H) && isequal(m.history,fresh.history));
        assert(isequal(m.idx(:),J(:)) && isa(H,o.precision) && isequal(H,m.params.H));
        verify_fit(m,A,Y,b.alpha);
        [Hu,mu]=gdnmf_paper(X,[],[],K,b,cache);
        verify_fit(mu,A,zeros(0,0,o.precision),0);
        b.alpha=0;
        [Hz,mz]=gdnmf_paper(X,J,labels,K,b,cache);
        assert(isequal(Hu,Hz) && isequal(mu.history,mz.history) && isempty(mz.idx));
        assert(all(mz.history(:,3)==0) && isequal(rng,state));
    end
    a=gdnmf_pretrain(X,o);
    assert(isequal(gdnmf_paper(X,mask,labels(p),K,o,a), ...
                   gdnmf_paper(X,ordered,labels(p),K,o,a)));
    b=o; b.right=1; b.max_iter=0;
    [H,m]=gdnmf_paper(X,J,labels,K,b,a);
    assert(isequal(H,a.G{1}) && isempty(m.params.R) && isempty(m.steps));
    b.right=3; must_fail(@() gdnmf_paper(X,J,labels,K,b,a));
    b=o; b.decay_rate=.5; must_fail(@() gdnmf_paper(X,J,labels,K,b,a));
    must_fail(@() gdnmf_pretrain(X,o,ones(3,size(X,2))));
    must_fail(@() gdnmf_pretrain(X,o,ones(4,size(X,2)-1)));
    must_fail(@() gdnmf_pretrain(X,o,zeros(4,size(X,2))));
    must_fail(@() gdnmf_paper(X,J,ones(1,size(X,2)),K,o));
    must_fail(@() gdnmf_paper(X,[1 1],[2 3],K,o));
    must_fail(@() gdnmf_paper(X,mask(2:end),labels,K,o));
    must_fail(@() gdnmf_paper(X,J,labels+1,K,o));
    must_fail(@() gdnmf_paper(fliplr(X),J,labels,K,o,a));
    must_fail(@() gdnmf_paper(X(:,1:end-1),J,labels,K,o,a));
    assert(isequal(rng,state));
end
fprintf('Paper tests passed for layerwise MU, sequential readouts, masks and branches.\n');
end

function verify_pretraining(X,o,a)
% The literal products in the authors' my_nmf have a different association
% from the smaller Gram products used by gdnmf_pretrain.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.seed,'twister');
[F,B,e1]=once(X,8);
[S,G,e2]=once(B,8);
[Fl,L,e3]=once(sqrt(F),4);
[R,H,e4]=once(sqrt(G),4);
actual={a.F{1},a.S,a.G{1},a.F{2},a.L{1},a.R{1},a.G{2}};
expected={F,S,G,Fl,L,R,H};
for j=1:numel(actual), close_to(actual{j},expected{j},o.precision); end
close_to([a.trace{:}],[e1 e2 e3 e4],o.precision);
end

function [W,H,v]=once(X,k)
W=rand(size(X,1),k,class(X)); H=rand(k,size(X,2),class(X));
W=W.*((X*H')./(W*H*H'+eps));
H=H.*((W'*X)./(W'*W*H+eps));
v=double(norm(X-W*H,'fro'))^2;
end

function verify_readouts(X,a,J,Y,alpha)
% Eqs. (24)-(26), using a dense mask as an independent reference.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
p=class(X); K=size(Y,1); n=size(X,2);
M.branch='both'; M.F=a.F{2}; M.H=a.G{2}; M.S=a.S; M.L=a.L; M.R=a.R;
F=(M.F*M.L{1}).^2; H=M.H; G=(M.R{1}*H).^2;
M.W=rand(size(X,1),size(H,1),p);
M.U=rand(K,size(G,1),p); M.V=rand(K,size(H,1),p);
Q=zeros(n,n,p); Q(J,J)=eye(numel(J),p);
T=zeros(K,n,p); T(:,J)=Y;
D=F*M.S*G;
W=M.W.*((X*H')./((D+M.W*H)*H'));
U=M.U.*((alpha*T*Q*Q'*G')./(alpha*(M.U*G+M.V*H)*Q*Q'*G'));
% The second label head must use the just-updated U.
V=M.V.*((alpha*T*Q*Q'*H')./(alpha*(U*G+M.V*H)*Q*Q'*H'));
[f,~,c,N]=gdnmf_objective(M,X,J,Y,alpha,[],true,true);
close_to(N.W,W,p); close_to(N.U,U,p); close_to(N.V,V,p);
assert(~any(any(N.U([1 3],:))) && ~any(any(N.V([1 3],:))));
E=D+W*H-X; B=(U*G+V*H-T)*Q;
close_to(c.E,E,p); close_to(c.B,alpha*B(:,J),p);
close_to(f,.5*(double(norm(E,'fro'))^2+alpha*double(norm(B,'fro'))^2),p);
assert(f<=gdnmf_objective(M,X,J,Y,alpha));
end

function verify_sweep(X,a,J,labels,Y,o)
% Rebuild a complete accepted sweep from the initial common-state gradient.
K=size(Y,1); o.max_iter=0;
[H,start]=gdnmf_paper(X,J,labels,K,o,a);
P=start.params;
assert(isequal(H,a.G{2}) && isequal(P.F,a.F{2}) && isequal(P.S,a.S));
assert(isequal(P.L,a.L) && isequal(P.R,a.R) && ~start.warm);
[~,g]=gdnmf_objective(P,X,J,Y,o.alpha);
o.max_iter=1;
[~,m]=gdnmf_paper(X,J,labels,K,o,a);
assert(numel(m.steps)==1 && m.steps(1)>0);
s=m.steps(1); p=class(X);
step=@(x,d)max(0,x-s*(d*(norm(x,'fro')/norm(d,'fro'))));
P.H=step(P.H,g.H); P.F=step(P.F,g.F); P.S=step(P.S,g.S);
P.L{1}=step(P.L{1},g.L{1}); P.R{1}=step(P.R{1},g.R{1});
[f,~,~,Q]=gdnmf_objective(P,X,J,Y,o.alpha,[],true,true);
for k={'F','S','H','W','U','V'}
    close_to(m.params.(k{1}),Q.(k{1}),p);
end
close_to(m.params.L{1},Q.L{1},p); close_to(m.params.R{1},Q.R{1},p);
close_to(f,m.history(end,1),p);
end

function verify_fit(m,X,Y,alpha)
M=m.params;
variables={M.H,M.F,M.S,M.L{:},M.R{:},M.W,M.U,M.V};
for j=1:numel(variables)
    v=variables{j}; assert(all(isfinite(v(:))) && all(v(:)>=0));
end
v=m.history;
assert(size(v,1)>1 && all(isfinite(v(:))) && all(v(:)>=0));
assert(all(diff(v(:,1))<=0) && v(end,1)<v(1,1));
close_to(v(:,1),v(:,2)+v(:,3),class(X));
[f,~,c]=gdnmf_objective(M,X,m.idx,Y,alpha);
close_to([f c.reconstruction c.supervision],v(end,:),class(X));
close_to(m.G1,c.G{1},class(X));
end

function close_to(x,y,p)
assert(isequal(size(x),size(y)));
x=double(x(:)); y=double(y(:));
assert(norm(x-y)<=256*eps(p)*max(1,norm(y)));
end

function must_fail(f)
failed=false;
try
    f();
catch
    failed=true;
end
assert(failed,'Expected invalid inputs to be rejected.');
end
