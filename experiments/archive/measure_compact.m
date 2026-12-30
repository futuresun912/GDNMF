function measure_compact(id,compact,folder)
%MEASURE_COMPACT Measure one configuration per fresh Octave process.
% Usage from a checkout with public data in data/, on Linux:
%   octave-cli -qf --eval "addpath experiments; measure_compact('P27',false)"
%   octave-cli -qf --eval "addpath experiments; measure_compact('P27',true)"
% maxrss is process-wide, including pretraining and input data.
if nargin<3, folder='data'; end
assert(exist('OCTAVE_VERSION','builtin')~=0 && isunix && ~ismac);
s=load(fullfile(folder,[id '.mat']));
X=s.X; K=max(s.y); n=numel(s.y);
rng(151092,'twister'); p=randperm(n); J=p(1:ceil(.1*n));
o=gdnmf_v6_config('fast'); o.seed=161092; o.compact=compact;
a=gdnmf_pretrain(X,o);
ts=cputime; timer=tic;
[H,m]=gdnmf_paper(X,J,s.y(J),K,o,a);
wall=toc(timer); cpu=cputime-ts;
usage=getrusage();
fprintf('%s,%d,%d,%.8g,%.8g,%.15g,%.15g\n',id,compact,usage.maxrss,wall,cpu,m.history(end,1),norm(double(H),'fro'));
end
