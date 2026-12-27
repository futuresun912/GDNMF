function test_v2()
%TEST_V2 Paired initialization, tied constraints and label isolation.
% Run from the project root with addpath experiments; test_v2.
state=rng; oldpath=path;
restore=onCleanup(@()rng(state)); %#ok<NASGU>
reset=onCleanup(@()path(oldpath)); %#ok<NASGU>
addpath(fileparts(fileparts(mfilename('fullpath'))));
rng(327,'twister');
X=.05+rand(16,37); K=4;
% Unsorted, noncontiguous training indices. One class is never observed.
I=[32 7 1 11 26 3 17 6 14]; y=[2 4 2 1 1 2 2 1 4];
before=rng;
for precision={'single','double'}
    o=gdnmf_config(X,K);
    o.precision=precision{1}; o.max_iter=4; o.tol=0;
    cache=gdnmf_graph(X,K,o);
    assert(isequal(rng,before) && issparse(cache.P));
    assert(all(nonzeros(cache.P)>0) && max(abs(full(sum(cache.P,2))-1))<1e-10);
    assert(isequal(size(cache.H),[o.rank size(X,2)]));
    assert(isequal(cache.H,gdnmf_warm(cache,[],[],o)));
    free=setdiff(1:size(X,2),I(1:3));
    tiny=gdnmf_warm(cache,I(1:3),y(1:3),o);
    assert(isequal(tiny(:,free),cache.H(:,free)));
    H0=gdnmf_warm(cache,I,y,o);
    assert(isa(H0,o.precision) && valid(H0));
    ref=o; ref.reference_layout=true;
    assert(norm(H0-gdnmf_warm(cache,I,y,ref),'fro')<1e-10);
    assert(isequal(H0,gdnmf_warm(cache,I',y',o)));
    unassisted=o; unassisted.guidance=0;
    assert(isequal(cache.H,gdnmf_warm(cache,I,y,unassisted)));

    assert(isequal(gdnmf_v2(X,I,y,K,o),gdnmf_refine(X,H0,I,y,K,o)));
    mask=false(1,size(X,2)); mask(I)=true; [~,ix]=sort(I);
    assert(isequal(gdnmf_v2(X,mask,y(ix),K,o),gdnmf_v2(X,sort(I),y(ix),K,o)));
    noLabels=o; noLabels.alpha=0;
    assert(isequal(gdnmf_v2(X,I,y,K,noLabels),gdnmf_v2(X,[],[],K,o)));
    configs={'both',2,2; 'both',2,1; 'both',1,2; 'both',1,1; ...
        'both',3,2; 'both',2,3; 'deep',2,2; 'shallow',2,2};
    for j=1:size(configs,1)
        a=o; a.branch=configs{j,1}; a.left=configs{j,2}; a.right=configs{j,3};
        [H,m]=gdnmf_refine(X,H0,I,y,K,a);
        check_fit(H,m,X,H0,I,y,K);
        assert(isequal(m.init,H0),'Soft decoder changed the shared starting embedding.');
        assert(numel(m.params.L)==(~strcmp(a.branch,'shallow'))*(a.left-1));
        assert(numel(m.params.R)==(~strcmp(a.branch,'shallow'))*(a.right-1));
        if j==1
            assert(m.history(end,1)<m.history(1,1) && ~isequal(H,H0));
            assert(isequal(H,gdnmf_refine(X,H0,I',y',K,a)));
            init=a; init.max_iter=0;
            [first,z]=gdnmf_refine(X,H0,I,y,K,init);
            assert(isequal(first,H0) && isequal(z.history,m.history(1,:)));
        end
        a.tie=true;
        [Ht,t]=gdnmf_refine(X,H0,I,y,K,a);
        check_fit(Ht,t,X,H0,I,y,K);
        free=setdiff(1:size(H0,2),I);
        assert(isequal(t.init(:,free),H0(:,free)));
        for cls=unique(y)
            J=I(y==cls);
            err=bsxfun(@minus,t.init(:,J),mean(H0(:,J),2));
            assert(max(abs(err(:)))<10*eps(o.precision));
            assert(isequal(Ht(:,J),repmat(Ht(:,J(1)),1,numel(J))));
            assert(isequal(t.G1(:,J),repmat(t.G1(:,J(1)),1,numel(J))));
        end
        assert(isequal(rng,before),'Fit changed caller RNG.');
    end
    % With a fixed external start, turning off the loss discards labels and ties.
    [H,m]=gdnmf_refine(X,H0,[],[],K,o);
    a=o; a.alpha=0; a.tie=true;
    [Hz,z]=gdnmf_refine(X,H0,I,y,K,a);
    assert(isequal(H,Hz) && isequal(m.history,z.history) && isempty(z.idx));
    assert(isequal(H,gdnmf_refine(X,H0,I,1+mod(y,K),K,a)));
    assert(all(m.history(:,3)==0));
    [Hs,s]=gdnmf_refine(X,tiny,I(1),y(1),K,o);
    check_fit(Hs,s,X,tiny,I(1),y(1),K);
end
test_prototype(X,K,I,y);
test_inputs(X,K,cache,H0,o);
test_components();
assert(isequal(rng,before));
fprintf('V2 tests passed for both precisions, eight architectures and both constraint modes.\n');
end

function check_fit(H,m,X,H0,I,y,K)
assert(isequal(size(H),size(H0)) && isequal(m.params.H,H));
assert(isa(H,m.opts.precision) && valid(m.G1) && valid(m.history));
assert(all(diff(m.history(:,1))<=0) && size(m.history,1)<=m.opts.max_iter+1);
A=m.params;
blocks={A.S,A.F,A.W,A.H,A.U,A.V,A.L{:},A.R{:}};
for i=1:numel(blocks), assert(valid(blocks{i})); end
Y=cast(full(sparse(y,1:numel(y),1,K,numel(I))),m.opts.precision);
[f,~,c]=gdnmf_objective(A,cast(X,m.opts.precision),I,Y,m.opts.alpha);
assert(f==m.history(end,1) && isequal(c.G{1},m.G1));
end

function ok=valid(A)
ok=all(isfinite(A(:))) && all(A(:)>=0);
end

function test_prototype(X,K,I,y)
o=struct('init','prototype','pre_iter',4,'max_iter',4,'decay_rate',.5,'seed',310);
for g={'cosine','log','contrast','residual','hellinger'}
    o.geometry=g{1};
    [H,m]=gdnmf_fit(X,I,y,K,o);
    assert(isequal(size(H),[4 size(X,2)]) && valid(H));
    assert(all(diff(m.history(:,1))<=0) && isequal(H,gdnmf_fit(X,I,y,K,o)));
end
Hu=gdnmf_fit(X,[],[],K,o); o.alpha=0;
assert(isequal(Hu,gdnmf_fit(X,I,y,K,o)));
o.patience=0; must_fail(@()gdnmf_fit(X,I,y,K,o));
end

function test_inputs(X,K,c,H,o)
must_fail(@()gdnmf_config(X,K,'unknown'));
must_fail(@()gdnmf_graph(-X,K,o));
must_fail(@()gdnmf_graph(0*X,K,o));
must_fail(@()gdnmf_graph(X,size(X,2),o));
bad=o; bad.rank=size(X,2)+1; must_fail(@()gdnmf_graph(X,K,bad));
must_fail(@()gdnmf_refine(X,-H,[],[],K,o));
must_fail(@()gdnmf_refine(X,H(:,2:end),[],[],K,o));
must_fail(@()gdnmf_refine(X,0*H,[],[],K,o));
bad=o; bad.max_iter=-1; must_fail(@()gdnmf_refine(X,H,[],[],K,bad));
bad=o; bad.alpha=-1; must_fail(@()gdnmf_refine(X,H,[],[],K,bad));
bad={[],1; [1 1],[1 2]; [3 2],1; 0,2; size(X,2)+1,1; 1,K+1; 2,NaN};
for j=1:size(bad,1)
    a=bad{j,1}; b=bad{j,2};
    must_fail(@()gdnmf_refine(X,H,a,b,K,o));
    must_fail(@()gdnmf_warm(c,a,b,o));
end
end

function test_components()
% More disconnected components than spectral dimensions. No label may
% cross from the first two components into the other six.
X=kron(eye(8),ones(1,4)); K=4;
o=gdnmf_config(X,K); o.neighbors=3;
c=gdnmf_graph(X,K,o); H=gdnmf_warm(c,1:8,ones(1,8),o);
assert(valid(c.H) && valid(H) && all(sum(c.H,1)>0) && all(sum(H,1)>0));
assert(isequal(c.H(:,9:end),H(:,9:end)));
end

function must_fail(f)
state=rng; failed=false;
try
    f();
catch
    failed=true;
end
assert(failed && isequal(rng,state),'Invalid input accepted or caller RNG changed.');
end
