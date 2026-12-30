function test_v7()
%TEST_V7 Exercise paired starts, inertial MU, and matched model controls.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(24501,'twister');
X=.01+rand(24,41); K=4; J=[8 9 4 2 10 31 30 28]; y=[1 3 2 2 4 1 2 4];
v=gdnmf_v7_config(X,K);
assert(v.whitening==.20);
legacy=rmfield(v,'whitening'); quarter=v; quarter.whitening=.25;
assert(isequal(gdnmf_spectral(X,K,legacy),gdnmf_spectral(X,K,quarter)));
for exponent=[-.01 .51 NaN Inf]
    z=v; z.whitening=exponent; fails(@()gdnmf_spectral(X,K,z));
end
for precision={'single','double'}
    o=v; o.precision=precision{1}; o.pre_tol=0; o.tol=0;
    o.right_iter=9; o.max_iter=4;
    before=rng;
    [P,info]=gdnmf_spectral(X,K,o);
    k=ceil(min(size(X))*o.decay_rate); r=ceil(k*o.decay_rate);
    assert(info.width==r && info.rank==min(K,r) && info.components>0);
    check_code(P,r,size(X,2),o.precision);
    [a,code]=gdnmf_start(X,K,o);
    assert(isequal(code,P) && isequal(a,gdnmf_start(X,K,o,'early',P)));
    assert(a.warm && isempty(a.trace{2}) && isequal(a.S,eye(k,o.precision)));
    assert(numel(a.trace{4})==o.right_iter && numel(a.trace{1})==o.pre_iter);
    % Reconstruct the early lift independently. Each row's total mass
    % across copies is the square of its original spectral coefficient.
    B=zeros(k,size(X,2),o.precision);
    for i=1:r
        rows=i:r:k;
        B(rows,:)=repmat(P(i,:).^2/numel(rows),numel(rows),1);
    end
    B=B/(2*mean(B(:)));
    direct=gdnmf_pretrain(X,o,[],B);
    assert(norm(double(a.G{1}-direct.G{1}),'fro')<100*eps(o.precision)*numel(B));
    late=gdnmf_start(X,K,o,'late',P);
    assert(isequal(late,gdnmf_pretrain(X,o,P)));
    [plain,blank]=gdnmf_start(X,K,o,'random');
    assert(isempty(blank) && ~plain.warm && isequal(plain,gdnmf_pretrain(X,o)));
    assert(~isequal(a.G{2},late.G{2}) && isequal(plain.G{1},late.G{1}));
    assert(isequal(before,rng));
    % Zero extrapolation must preserve the plain trajectory. A high
    % momentum must never accept a worsening or nonfinite sweep.
    z=o; z.momentum=0; zero=gdnmf_pretrain(X,z);
    assert(isequal(plain.trace,zero.trace) && isequal(plain.G,zero.G));
    z.momentum=.97; z.right_iter=30; z.pre_iter=30;
    for mode={'early','random'}
        boosted=gdnmf_start(X,K,z,mode{1});
        for i=[1 3 4]
            f=boosted.trace{i};
            assert(~isempty(f) && all(isfinite(f)) && all(diff(f)<=0));
        end
        assert(all(boosted.G{2}(:)>=0));
        % The final factors must match the last accepted residual,
        % including a rollback of the extrapolation on a rejected sweep.
        D=double(boosted.R{1})*double(boosted.G{2})-sqrt(double(boosted.G{1}));
        err=abs(norm(D,'fro')^2-boosted.trace{4}(end));
        assert(err<=500*eps(o.precision)*max(1,sum(double(boosted.G{1}(:)))));
    end
    [H,ref]=gdnmf_paper(X,J,y,K,o,a);
    check_fit(ref);
    z=o; z.compact=false;
    [V,big]=gdnmf_paper(X,J,y,K,z,a);
    assert(isequal(H,V) && isequal(ref.history,big.history));
    for left=[false true]
        for right=[false true]
            z=o; z.freeze_left=left; z.freeze_right=right;
            [U,m]=gdnmf_paper(X,J,y,K,z,a);
            check_fit(m);
            assert(isequal(ref.history(1,:),m.history(1,:)));
            assert(isequal(m.params.F,a.F{2})==left);
            assert(isequal(m.params.L,a.L)==left && isequal(m.params.R,a.R)==right);
            assert(~isequal(U,a.G{2}));
        end
    end
    z=o; z.left=1; c=a; c.F{1}=(a.F{2}*a.L{1}).^2;
    [~,collapsed]=gdnmf_paper(X,J,y,K,z,c);
    assert(isempty(collapsed.params.L) && isequal(collapsed.history(1,:),ref.history(1,:)));
    check_fit(collapsed);
    % Exercise the compact-cache rollback path on a rejected first step.
    z=o; z.step=1e15;
    [U,m]=gdnmf_paper(X,J,y,K,z,a);
    assert(strcmp(m.stop,'line_search') && isempty(m.steps) && isequal(U,a.G{2}));
    assert(isequal(m.G1,(a.R{1}*a.G{2}).^2));
    bad=@(b)gdnmf_pretrain(X,o,[],b);
    fails(@()bad(B(2:end,:))); fails(@()bad(-B)); fails(@()bad(zeros(size(B))));
    fails(@()bad(nan(size(B)))); fails(@()bad(inf(size(B))));
    fails(@()gdnmf_start(X,K,o,'late',P(:,1:end-1)));
    fails(@()gdnmf_start(X,1,o,'early',P));
    fails(@()gdnmf_start(X,size(X,2),o,'late',P));
    fails(@()gdnmf_start(X,K,o,'random',P));
    fails(@()gdnmf_start(X,K,o,'unknown'));
    fails(@()gdnmf_start(X,K,o,'early',zeros(size(P))));
    z=o; z.right=1; fails(@()gdnmf_pretrain(X,z,B));
    z=o; z.right_iter=0; fails(@()gdnmf_pretrain(X,z));
    z=o; z.identity_bridge=1; fails(@()gdnmf_pretrain(X,z));
    for value=[-.1 1 Inf NaN]
        z=o; z.momentum=value; fails(@()gdnmf_pretrain(X,z));
    end
    z=o; z.seed=-1; fails(@()gdnmf_pretrain(X,z));
    assert(isequal(before,rng));
end
% Both covariance orientations, tiny n, duplicate points, and eigs.
for A={[1 2 3],repmat(eye(6),1,3),rand(21,8),rand(9,513)}
    x=A{1}; before=rng;
    [P,info]=gdnmf_spectral(x,2,v);
    check_code(P,info.width,size(x,2),v.precision);
    assert(isequal(before,rng));
end
% Eight disconnected components have eight unit eigenvalues, including
% on the sparse path. Check that each has an explicit representative.
Z=repmat(eye(8),1,70);
z=v; z.decay_rate=1;
[C,info]=gdnmf_spectral(Z,8,z);
assert(info.connected==8 && info.stationary==8 && info.residual<1e-8);
assert(min(max(C,[],1))>.5);
% Duplicate clusters plus a singleton with all edge weights underflowing.
Z0=[repmat(eye(3),1,20),[0;0;0]];
[H0,t0]=gdnmf_spectral(Z0,3,z);
assert(t0.connected==4 && t0.stationary==3 && all(isfinite(H0(:))));
Z=[Z;zeros(4,size(Z,2))];
[~,info]=gdnmf_spectral(Z,10,z);
assert(info.connected==8 && info.stationary==8 && info.residual<1e-8);
fails(@()gdnmf_spectral(ones(6,9),2,v));
fails(@()gdnmf_spectral(.1*ones(11,33),2,v));
fails(@()gdnmf_spectral(X,1,v)); fails(@()gdnmf_spectral(X,size(X,2),v));
fails(@()gdnmf_spectral(-X,K,v)); fails(@()gdnmf_spectral(sparse(X),K,v));
fprintf('V7 tests passed for early/late/random starts, momentum and paired controls.\n');
end

function check_code(P,r,n,precision)
assert(isequal(size(P),[r n]) && isa(P,precision));
assert(all(isfinite(P(:))) && all(P(:)>0));
end

function check_fit(m)
assert(~isempty(m.steps) && all(isfinite(m.history(:))));
assert(all(m.encoder_loss<=m.history(1:end-1,1)) && all(m.history(2:end,1)<=m.encoder_loss));
end

function fails(action)
before=rng; failed=false;
try, action(); catch, failed=true; end
assert(failed && isequal(before,rng),'Expected a rejection without changing RNG state.');
end
