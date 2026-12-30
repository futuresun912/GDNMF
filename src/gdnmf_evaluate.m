function [scores, details, pred] = gdnmf_evaluate(H, y, K, repeats, seed, idx, cacheMB, fast, centers, centersOnly)
%GDNMF_EVALUATE Cluster columns of the last-layer representation.
% scores = [Hungarian ACC, arithmetic NMI, micro purity], averaged over
% independent k-means++ starts. details.all and details.unlabeled each
% contain one row per start. pred(:,r) gives the raw clusters at start r.
% idx identifies labeled samples. It only affects the additional metrics
% on the complement, which use their own optimal cluster-to-class mapping.
% With no unlabeled samples these metrics are NaN.
% Optional cacheMB limits an extra double Gram matrix (MiB, default 0).
% Only k-means++ seeding uses the cache. Roundoff can change near ties.
% If it would exceed the budget, use the original streaming products.
% fast=false retains the V5 full Lloyd and Hungarian steps for parity tests.
% Optional centers is K by repeats. Each column specifies distinct
% observation indices. Reuse details.centers to compare representations
% with identical column order. Omit it for ordinary independent seeding.
% To draw starts without labels, Lloyd iterations or scoring, call
% [~,d] = gdnmf_evaluate(H,[],K,repeats,seed,[],cacheMB,true,[],true).
% Only d.centers is populated. Scores and predictions are empty.
if nargin < 10 || isempty(centersOnly), centersOnly=false; end
validateattributes(centersOnly, {'logical','numeric'}, {'scalar','real'});
assert(centersOnly==0 || centersOnly==1, 'Expected a Boolean centersOnly flag.');
if nargin < 9, centers=[]; end
if nargin < 8 || isempty(fast), fast = true; end
validateattributes(fast, {'logical','numeric'}, {'scalar','real'});
assert(fast==0 || fast==1, 'Expected a Boolean fast flag.');
if nargin < 4 || isempty(repeats), repeats = 10; end
if nargin < 5 || isempty(seed), seed = 123; end
if nargin < 6, idx = []; end
if nargin < 7 || isempty(cacheMB), cacheMB = 0; end
validateattributes(cacheMB, {'numeric'}, {'scalar','real','finite','nonnegative'});
validateattributes(H, {'numeric'}, {'2d','nonempty','real','finite'});
n = size(H,2);
validateattributes(K, {'numeric'}, {'scalar','integer','>=',1,'<=',n});
validateattributes(repeats, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(seed, {'numeric'}, {'scalar','integer','>=',0,'<=',2^32-1});
if centersOnly
    assert(isempty(y) && isempty(idx) && isempty(centers), ...
        'Use empty labels, mask and center IDs when drawing starts only.');
else
    validateattributes(y, {'numeric'}, {'vector','numel',n,'integer','>=',1,'<=',K});
    y = double(y(:));
end
K = double(K);
if ~isempty(centers)
    validateattributes(centers,{'numeric'},{'size',[K repeats],'integer','>=',1,'<=',n});
    assert(all(all(diff(sort(double(centers),1),1,1)>0)),'Repeated center within a start.');
    centers=double(centers);
end
if ~centersOnly, unlabeled = true(n,1); end
if ~isempty(idx)
    if islogical(idx)
        assert(isvector(idx) && numel(idx)==n, 'A label mask needs n entries.');
    else
        validateattributes(idx, {'numeric'}, {'vector','integer','>=',1,'<=',n});
    end
    unlabeled(idx) = false;
end

state = rng;
restore = onCleanup(@() rng(state)); %#ok<NASGU>
rng(double(seed),'twister');
% A common translation improves the stability of squared distances.
% Distances use the original Euclidean geometry, including for single H.
X = double(H);
X = bsxfun(@minus, X, mean(X,2));
norm2 = sum(X.*X,1);
gram = [];
if isempty(centers) && K > 1 && K < n && ~issparse(X) && 8*n*n <= double(cacheMB)*2^20
    gram = X'*X;
end
% Only seeding consumes random numbers. Skipping the rest of each
% replicate therefore leaves the exact sequence of sample IDs unchanged.
if centersOnly
    scores=[]; pred=[];
    details.centers=zeros(K,repeats);
    for r=1:repeats
        details.centers(:,r)=choose_centers(X,norm2,K,gram,fast)';
    end
    return
end
if nargout>2, pred = zeros(n,repeats); end
details.all = zeros(repeats,3);
details.unlabeled = nan(repeats,3);
details.iterations = zeros(repeats,1);
details.centers = zeros(K,repeats);
for r = 1:repeats
    if isempty(centers)
        first=choose_centers(X,norm2,K,gram,fast);
    else
        first=centers(:,r)';
    end
    details.centers(:,r)=first(:);
    [z, details.iterations(r)] = cluster_once(X,norm2,K,first,fast);
    if nargout>2, pred(:,r) = z; end
    details.all(r,:) = metrics(y, z, K, fast);
    if all(unlabeled)
        details.unlabeled(r,:) = details.all(r,:);
    elseif any(unlabeled)
        details.unlabeled(r,:) = metrics(y(unlabeled), z(unlabeled), K, fast);
    end
end
scores = mean(details.all,1);
end

function seeds = choose_centers(X,norm2,K,gram,fast)
n = size(X,2);
if K == n
    % Preserve the legacy random assignments by inverting the permutation.
    seeds=zeros(1,n);
    seeds(randperm(n))=1:n;
    return
end
% k-means++ maintains only the nearest squared distance for each point.
useLookup = fast && exist('OCTAVE_VERSION','builtin') ~= 0;
trials = 2+floor(log(K));
u = rand(trials,K);
seeds = zeros(1,K);
seeds(1) = 1 + floor(n*u(1));
chosen = false(1,n);
nearest = inf(1,n);
for k = 2:K
    i = seeds(k-1);
    chosen(i) = true;
    if isempty(gram), dots = X(:,i)'*X;
    else, dots = gram(:,i)'; end
    d = norm2 + norm2(i) - 2*dots;
    nearest = min(nearest, max(0,d));
    nearest(chosen) = 0;
    sums = cumsum(nearest);
    if sums(end) > 0
        % Greedy k-means++ takes the candidate with lowest inertia.
        % This uses only features, and still produces just one Lloyd run.
        if useLookup
            % First strictly greater cumulative weight, including ties.
            candidates = 1 + lookup(sums,u(:,k)'*sums(end));
        else
            candidates = zeros(1,trials);
            for j=1:trials
                candidates(j)=find(sums > u(j,k)*sums(end),1);
            end
        end
        if isempty(gram), dots = X(:,candidates)'*X;
        else, dots = gram(:,candidates)'; end
        distances=bsxfun(@plus,norm2(candidates)',norm2)-2*dots;
        [~,best]=min(sum(bsxfun(@min,nearest,max(0,distances)),2));
        seeds(k)=candidates(best);
    else
        % Fewer distinct observations than requested centers.
        left = find(~chosen);
        seeds(k) = left(1 + floor(u(1,k)*numel(left)));
    end
end
end

function [z,iter]=cluster_once(X,norm2,K,seeds,fast)
n=size(X,2);
if K==n
    z=zeros(n,1); z(seeds)=1:n; iter=1;
    return
end
C = X(:,seeds);
z = zeros(n,1);
batch = max(1,floor(2^20/K));
active = true(K,1);
partial = fast && ~issparse(X) && n <= batch && K>=8;
% Bound changes from using differently shaped GEMMs in double precision.
% Revert to the full product on close decisions, preserving tie behavior.
tol = 64*size(X,1)*eps(max(norm2));
for iter = 1:300
    % The squared norm of x is constant across centers. Bound the size
    % of temporary K-by-batch distance blocks on larger inputs.
    offset = sum(C.*C,1)';
    if n <= batch
        fullStep = true;
        if partial && nnz(active)<K/3
            % A point assigned to an unchanged center need only consider
            % moving competitors. Points at moving centers compare to all.
            moved = find(active);
            ix = find(active(ids));
            A = bsxfun(@minus,offset(moved),2*(C(:,moved)'*X));
            [d,j] = min(A,[],1);
            A(j + numel(moved)*(0:n-1)) = Inf;
            ambiguous = (abs(d-dist)<=tol) | (d<dist & min(A,[],1)<=d+tol);
            ambiguous(ix) = false;
            if ~any(ambiguous)
                A = bsxfun(@minus,offset,2*(C'*X(:,ix)));
                [q,r] = min(A,[],1);
                A(r + K*(0:numel(ix)-1)) = Inf;
                if all(min(A,[],1)>q+tol)
                    fullStep = false;
                    better = d < dist;
                    ids(better) = moved(j(better));
                    dist(better) = d(better);
                    ids(ix) = r;
                    dist(ix) = q;
                end
            end
        end
        if fullStep
            [dist, ids] = min(bsxfun(@minus, offset, 2*(C'*X)),[],1);
        end
    else
        dist = zeros(1,n);
        ids = zeros(1,n);
        for first = 1:batch:n
            ix = first:min(first+batch-1,n);
            [dist(ix), ids(ix)] = min(bsxfun(@minus, offset, 2*(C'*X(:,ix))),[],1);
        end
    end
    count = accumarray(ids(:), 1, [K 1]);
    relocated = any(count == 0);
    if relocated && partial && ~fullStep
        % Preserve the original distance ordering for farthest-point ties.
        [dist, ids] = min(bsxfun(@minus,offset,2*(C'*X)),[],1);
        count = accumarray(ids(:),1,[K 1]);
        relocated = any(count==0);
    end
    if relocated
        % Relocate a far point without creating another empty cluster.
        [~, order] = sort(dist + norm2,'descend');
        p = 1;
        for empty = find(count == 0)'
            while count(ids(order(p))) <= 1, p = p+1; end
            j = order(p);
            count(ids(j)) = count(ids(j)) - 1;
            ids(j) = empty;
            count(empty) = 1;
            p = p+1;
        end
    end
    changed = z~=ids(:);
    if ~any(changed), break; end
    if partial && iter>1 && ~relocated
        active(:) = false;
        active(z(changed)) = true;
        active(ids(changed)) = true;
    elseif partial
        active(:) = true;
    end
    z = ids(:);
    C = X * sparse((1:n)', z, 1./count(z), n, K);
end
end

function score = metrics(y, z, K, fast)
N = numel(y);
T = full(sparse(y,z,1,K,K));
purity = sum(max(T,[],1))/N;
acc = assignment_weight(T, fast)/N;
rows = sum(T,2);
cols = sum(T,1)';
[i,j,w] = find(T);
mi = sum(w .* log((N*w)./(rows(i).*cols(j))));
rows = rows(rows > 0);
cols = cols(cols > 0);
entropy_sum = -sum(rows.*log(rows/N)) - sum(cols.*log(cols/N));
if entropy_sum > 0
    nmi = min(1,max(0,2*mi/entropy_sum));
else
    nmi = 1;
end
score = [acc nmi purity];
end

function total = assignment_weight(T, fast)
% Maximum-weight Hungarian assignment. Grow one alternating tree per
% cluster. Row prices keep the matched edges tight. Prefer a free row
% on ties, which avoids long augmentations on sparse count tables.
K = size(T,1);
price = zeros(K,1);
match = zeros(K,1);
% All nonconflicting column maxima are already tight at zero prices.
% Pre-match one column for each preferred row before growing any trees.
[mx,preferred] = max(T,[],1);
[~, order] = sort(mx,'descend');
if fast
    first = accumarray(preferred(order)',(1:K)',[K 1],@min,0);
    used = first>0;
    match(used) = order(first(used));
    order(first(used)) = [];
end
for root = order
    gain = T(:,root) - price;
    parent = zeros(K,1);
    closed = false(K,1);
    while true
        best = max(gain(~closed));
        row = find(match == 0 & gain == best,1);
        if ~isempty(row), break; end
        row = find(~closed & gain == best,1);
        closed(row) = true;
        edge = T(:,match(row)) - price;
        via = edge + (best - edge(row));
        better = ~closed & via > gain;
        gain(better) = via(better);
        parent(better) = row;
    end
    price(closed) = price(closed) + gain(closed) - best;
    while parent(row) ~= 0
        match(row) = match(parent(row));
        row = parent(row);
    end
    match(row) = root;
end
total = sum(T((1:K)' + K*(match-1)));
end
