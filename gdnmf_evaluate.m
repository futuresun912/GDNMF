function [scores, details, pred] = gdnmf_evaluate(H, y, K, repeats, seed, idx, cacheMB)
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
validateattributes(y, {'numeric'}, {'vector','numel',n,'integer','>=',1,'<=',K});
y = double(y(:));
K = double(K);
unlabeled = true(n,1);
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
if K > 1 && K < n && ~issparse(X) && 8*n*n <= double(cacheMB)*2^20
    gram = X'*X;
end
pred = zeros(n,repeats);
details.all = zeros(repeats,3);
details.unlabeled = nan(repeats,3);
details.iterations = zeros(repeats,1);
for r = 1:repeats
    [z, details.iterations(r)] = cluster_once(X, norm2, K, gram);
    pred(:,r) = z;
    details.all(r,:) = metrics(y, z, K);
    if all(unlabeled)
        details.unlabeled(r,:) = details.all(r,:);
    elseif any(unlabeled)
        details.unlabeled(r,:) = metrics(y(unlabeled), z(unlabeled), K);
    end
end
scores = mean(details.all,1);
end

function [z, iter] = cluster_once(X, norm2, K, gram)
n = size(X,2);
if K == n
    z = randperm(n)';
    iter = 1;
    return
end
% k-means++ maintains only the nearest squared distance for each point.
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
        candidates = zeros(1,trials);
        for j=1:trials
            candidates(j)=find(sums > u(j,k)*sums(end),1);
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
C = X(:,seeds);
z = zeros(n,1);
batch = max(1,floor(2^20/K));
for iter = 1:300
    % The squared norm of x is constant across centers. Bound the size
    % of temporary K-by-batch distance blocks on larger inputs.
    offset = sum(C.*C,1)';
    if n <= batch
        [dist, ids] = min(bsxfun(@minus, offset, 2*(C'*X)),[],1);
    else
        dist = zeros(1,n);
        ids = zeros(1,n);
        for first = 1:batch:n
            ix = first:min(first+batch-1,n);
            [dist(ix), ids(ix)] = min(bsxfun(@minus, offset, 2*(C'*X(:,ix))),[],1);
        end
    end
    count = accumarray(ids(:), 1, [K 1]);
    if any(count == 0)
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
    if isequal(z, ids(:)), break; end
    z = ids(:);
    C = X * sparse((1:n)', z, 1./count(z), n, K);
end
end

function score = metrics(y, z, K)
N = numel(y);
T = full(sparse(y,z,1,K,K));
purity = sum(max(T,[],1))/N;
acc = assignment_weight(T)/N;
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

function total = assignment_weight(T)
% Maximum-weight Hungarian assignment. Grow one alternating tree per
% cluster. Row prices keep the matched edges tight. Prefer a free row
% on ties, which avoids long augmentations on sparse count tables.
K = size(T,1);
price = zeros(K,1);
match = zeros(K,1);
[~, order] = sort(max(T,[],1),'descend');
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
