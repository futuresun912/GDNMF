function test_gdnmf()
%TEST_GDNMF Deterministic MATLAB/Octave tests. No external data required.
oldPath = path;
oldRng = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldRng)); %#ok<NASGU>
addpath(fileparts(fileparts(mfilename('fullpath'))));
rng(740,'twister');
X = 0.1 + rand(9,13);
K = 3;
idx = [11 4 6 1];
labels = [3 1 2 2];
Y = full(sparse(labels,1:numel(idx),1,K,numel(idx)));
opts = struct('precision','double','alpha',1.7,'seed',19, ...
    'pre_iter',6,'max_iter',8,'tol',0,'decay_rate',0.6,'init','random');

% Both chains, one-sided decompositions and single-branch ablations.
cases = {'both',2,3; 'both',1,1; 'both',2,1; 'both',1,2; ...
         'both',2,2; 'deep',3,2; 'shallow',2,2};
worst = 0;
checked = 0;
for j = 1:size(cases,1)
    o = opts;
    o.branch = cases{j,1};
    o.max_L_left = cases{j,2};
    o.max_L_right = cases{j,3};
    start = o;
    start.max_iter = 0;
    [~,initial] = gdnmf_fit(X,idx,labels,K,start);
    assert(size(initial.history,1)==1 && isempty(initial.steps));
    [err,n] = check_gradient(initial.params,X,idx,Y,o.alpha);
    worst = max(worst,err);
    checked = checked+n;
    [H,m] = gdnmf_fit(X,idx,labels,K,o);
    assert(isequal(m.idx,idx) && isequal(H,m.params.H));
    assert(m.history(1,1)==initial.history(1,1));
    assert(numel(m.params.R)==(~strcmp(o.branch,'shallow'))*(o.max_L_right-1));
    assert(numel(m.params.L)==(~strcmp(o.branch,'shallow'))*(o.max_L_left-1));
    check_fit(m,X,Y);
end
fprintf('Checked %d partial derivatives, maximum scaled error %.3g.\n',checked,worst);

% Give the solver only the observed labels. Their order follows idx.
state = rng;
[H,m] = gdnmf_fit(X,idx,labels,K,opts);
[H2,m2] = gdnmf_fit(X,idx(:),labels(:),K,opts);
assert(isequal(rng,state) && isequal(H,H2) && isequal(m.history,m2.history));
mask = false(1,size(X,2));
mask(idx) = true;
[ordered,perm] = sort(idx);
assert(isequal(ordered,find(mask)));
assert(isequal(gdnmf_fit(X,mask,labels(perm),K,opts), ...
               gdnmf_fit(X,ordered,labels(perm),K,opts)));
expect_error(@() gdnmf_fit(X,idx,ones(1,size(X,2)),K,opts));
expect_error(@() gdnmf_fit(X,[1 1],[2 3],K,opts));
expect_error(@() gdnmf_fit(X,idx,[1 2 0 3],K,opts));

% Zero supervision must remove labels before initialization, including
% the optional graph warm start. Check both precisions and label paths.
for init = {'random','graph'}
    o = opts;
    o.init = init{1};
    if strcmp(o.init,'graph'), o.precision = 'single'; end
    [H0,m0] = gdnmf_fit(X,[],[],K,o);
    assert(isempty(m0.idx) && m0.opts.alpha==0 && all(m0.history(:,3)==0));
    check_fit(m0,cast(X,o.precision),zeros(0,0,o.precision));
    [H1,m1] = gdnmf_fit(X,idx,labels,K,o);
    assert(isa(H1,o.precision) && m1.history(1,3)>0);
    check_fit(m1,cast(X,o.precision),cast(Y,o.precision));
    o.alpha = 0;
    [Hz,mz] = gdnmf_fit(X,idx,labels,K,o);
    assert(isequal(H0,Hz) && isequal(m0.history,mz.history));
    assert(isequal(Hz,gdnmf_fit(X,idx,mod(labels,K)+1,K,o)));
end
check_metrics();
fprintf('All GDNMF tests passed.\n');
end

function [worst,count] = check_gradient(P,X,idx,Y,alpha)
[f,d,c] = gdnmf_objective(P,X,idx,Y,alpha);
[f2,d2] = gdnmf_objective(P,X,idx,Y,alpha,c);
assert(f2==f && isequal(d,d2));
% Check Eq. (10) independently with the full label residual masked at
% the end. The production implementation evaluates only observed columns.
[xhat,yhat] = reconstruct(P,size(Y,1));
expected = 0.5*norm(xhat-X,'fro')^2 + 0.5*alpha*norm(yhat(:,idx)-Y,'fro')^2;
assert(abs(f-expected)<=1e-12*max(1,abs(f)));
loss = @(p) gdnmf_objective(p,X,idx,Y,alpha);
worst = 0;
count = 0;
for field = {'F','S','H','L','R','W','U','V'}
    key = field{1};
    layers = 0;
    if iscell(P.(key)), layers = 1:numel(P.(key)); end
    for layer = layers
        A = P.(key);
        G = d.(key);
        if layer>0, A = A{layer}; G = G{layer}; end
        assert(isequal(size(A),size(G)));
        for j = 1:numel(A)
            h = 1e-6*max(1,abs(A(j)));
            plus = P;
            minus = P;
            if layer>0
                plus.(key){layer}(j) = A(j)+h;
                minus.(key){layer}(j) = A(j)-h;
            else
                plus.(key)(j) = A(j)+h;
                minus.(key)(j) = A(j)-h;
            end
            numeric = (loss(plus)-loss(minus))/(2*h);
            err = abs(numeric-G(j))/max([1 abs(numeric) abs(G(j))]);
            assert(err<2e-7,'Gradient mismatch in %s layer %d element %d.',key,layer,j);
            count = count + 1;
            worst = max(worst,err);
        end
    end
end
end

function [xhat,yhat] = reconstruct(P,K)
xhat = 0;
yhat = zeros(K,size(P.H,2));
if ~strcmp(P.branch,'shallow')
    F = P.F;
    G = P.H;
    for j = numel(P.L):-1:1, F = (F*P.L{j}).^2; end
    for j = numel(P.R):-1:1, G = (P.R{j}*G).^2; end
    xhat = F*(P.S*G);
    yhat = P.U*G;
end
if ~strcmp(P.branch,'deep')
    xhat = xhat + P.W*P.H;
    yhat = yhat + P.V*P.H;
end
end

function check_fit(m,X,Y)
P = m.params;
A = {P.F,P.S,P.H,P.W,P.U,P.V,P.L{:},P.R{:}};
for j = 1:numel(A)
    x = A{j};
    assert(all(isfinite(x(:))) && all(x(:)>=0));
end
v = m.history;
assert(size(v,1)==1+numel(m.steps) && all(m.steps>0));
assert(all(isfinite(v(:))) && all(v(:)>=0));
assert(all(diff(v(:,1))<=0) && v(end,1)<v(1,1));
assert(isequal(v(:,1),v(:,2)+v(:,3)));
[f,~,c] = gdnmf_objective(P,X,m.idx,Y,m.opts.alpha);
assert(f==v(end,1) && isequal(m.G1,c.G{1}));
end

function check_metrics()
% A non-greedy assignment on [4 3 0; 3 0 0; 0 1 2] gives ACC 8/13.
H = single([zeros(1,7) ones(1,4) 2 2]);
y = [1 1 1 1 2 2 2 1 1 1 3 3 3];
state = rng;
[s,d,p] = gdnmf_evaluate(H,y,3,[],[],[1:4 11]);
assert(isequal(state,rng) && isequal(size(p),[13 10]));
assert(max(abs(s-[8/13 0.47075166104687605 9/13]))<1e-12);
assert(max(abs(d.unlabeled(:)-1))<1e-12);
[s2,d2,p2] = gdnmf_evaluate(H,y(:),3);
assert(isequal(s2,s) && isequal(p,p2) && isequal(d2.all,d2.unlabeled));
[~,d,p] = gdnmf_evaluate(zeros(2,13),y,3,2,17,1:13);
assert(all(isnan(d.unlabeled(:))) && numel(unique(p(:,1)))==3);
assert(isequal(gdnmf_evaluate(ones(2,4),ones(4,1),1),[1 1 1]));
end

function expect_error(f)
failed = false;
try
    f();
catch
    failed = true;
end
assert(failed,'Expected invalid label input to be rejected.');
end
