function rows = benchmark_legacy(X, y, K, upstream, reps)
%BENCHMARK_LEGACY Paired fitting times in seconds, [upstream, gdnmf_fit].
% upstream points to the authors' GDNMF-GIT/func directory. Use a trusted
% checkout. X is features by samples, with labels in 1:K. Only the first
% ceil(0.1*n) labels are visible to either solver. Shuffle columns first
% if a representative labeled subset is needed.
%
% Both solvers run 8 updates per NMF factorization and 5 fine-tuning steps
% at depth 2/2 in double precision. The missing upstream PGD is supplied
% as a nonnegative projection. Timings exclude clustering. Equal update
% counts do not imply equal reconstruction losses or clustering quality.
if nargin < 5, reps = 3; end
validateattributes(reps, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(K, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(X, {'numeric'}, {'2d','nonempty','real','finite','nonnegative'});
X = double(X);
n = size(X, 2);
assert(isvector(y) && numel(y) == n, 'Supply one label per column of X.');
idx = 1:ceil(0.1*n);
validateattributes(y(idx), {'numeric'}, {'integer','>=',1,'<=',K});
% The original code one-hot encodes all labels before it applies its mask.
% Supply a valid dummy class outside the training index.
legacy_y = ones(n, 1);
legacy_y(idx) = y(idx);
opts = struct('init','random','pre_iter',8,'max_iter',5,'tol',0, ...
    'decay_rate',0.3,'alpha',0.1,'seed',17,'precision','double');
params = struct('num_cluster',K,'label_ratio',0.1,'lr',1e-13, ...
    'max_L_left',2,'max_L_right',2,'decay_rate',opts.decay_rate, ...
    'alpha',opts.alpha,'g_left',@(x) x.^2,'g_right',@(x) x.^2, ...
    'g_left_inv',@(x) x.^0.5,'g_right_inv',@(x) x.^0.5, ...
    'g_left_diff',@(x) 2.*x,'g_right_diff',@(x) 2.*x);

tmp = tempname;
[ok, msg] = mkdir(tmp);
assert(ok, '%s', msg);
oldpath = path;
oldrng = rng;
guard = onCleanup(@() cleanup_benchmark(tmp, oldpath, oldrng)); %#ok<NASGU>
prepare_upstream(upstream, tmp, opts);
addpath(tmp, '-begin');
clear gd2nmf_timed_upstream
rows = zeros(reps, 2);
for trial = 0:reps
    % Warm up both solvers once, then alternate which solver runs first.
    order = [1 2];
    if mod(trial, 2) == 0, order = [2 1]; end
    for solver = order
        if solver == 1
            timer = tic;
            rng(opts.seed, 'twister');
            [~,~,~,G,loss] = gd2nmf_timed_upstream(params, X, legacy_y);
            elapsed = toc(timer);
            assert(numel(loss) == opts.max_iter && all(isfinite(loss)), ...
                'Upstream solver failed to complete the requested budget.');
            H = G{end};
        else
            timer = tic;
            [H, model] = gdnmf_fit(X, idx, y(idx), K, opts); %#ok<ASGLU>
            elapsed = toc(timer);
        end
        assert(size(H,2) == n && all(isfinite(H(:))), 'Invalid embedding.');
        if trial > 0, rows(trial, solver) = elapsed; end
        clear G H model loss
    end
end
end

function prepare_upstream(upstream, tmp, opts)
% Local subfunctions isolate the original helper names from the caller's
% search path. Only a temporary copy is modified.
source = @(name) fileread(fullfile(upstream, [name '.m']));
entry = replace_once(source('run_GDNMF'), 'run_GDNMF(', 'gd2nmf_timed_upstream(');
nmf = replace_once(source('my_nmf'), 'for iter = 1:300', ...
    sprintf('for iter = 1:%d', opts.pre_iter));
nmf = replace_once(nmf, 'if abs(norm_new', 'if false && abs(norm_new');
fine = replace_once(source('fine_tune'), 'max_iter = 300;', ...
    sprintf('max_iter = %d;', opts.max_iter));
fine = replace_once(fine, 'if iter > 1 &&', 'if false && iter > 1 &&');
file = fullfile(tmp, 'gd2nmf_timed_upstream.m');
[fid, msg] = fopen(file, 'w');
assert(fid >= 0, '%s', msg);
closer = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, '%s\n', entry, source('initialize'), source('pre_train'), nmf, fine);
fprintf(fid, 'function x = PGD(x,g,lr,unused)\nx = max(x-lr*g,0);\nend\n');
end

function out = replace_once(src, token, replacement)
assert(numel(strfind(src, token)) == 1, ...
    'Unrecognized upstream source. Expected exactly one "%s".', token);
out = strrep(src, token, replacement);
end

function cleanup_benchmark(tmp, oldpath, oldrng)
clear gd2nmf_timed_upstream
path(oldpath);
rng(oldrng);
rmdir(tmp, 's');
end
