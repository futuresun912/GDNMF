function check_order(data,out)
%CHECK_ORDER Independently shuffle features and use a label permutation null.
if nargin<1, data='data'; end
if nargin<2, out='runs'; end
if ~exist(out,'dir'), mkdir(out); end
rng0=rng; restore=onCleanup(@()rng(rng0)); %#ok<NASGU>
s=load(fullfile(data,'P27.mat'));
n=numel(s.y); K=max(s.y);
rng(69001,'twister'); order=randperm(n); other=randperm(n);
X=s.X(:,order); y=s.y(order);
o=preset('P27'); o.seed=69002;
H=gdnmf_fit(X,[],[],K,o);
[~,actual,p]=gdnmf_evaluate(H,y,K,10,69003);
[~,control,z]=gdnmf_evaluate(H,y(other),K,10,69003);
assert(isequal(p,z),'Evaluation labels affected a cluster assignment.');
fid=fopen(fullfile(out,'order_test.csv'),'w');
assert(fid>=0); cleaner=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'repeat,acc,nmi,purity,null_acc,null_nmi,null_purity\n');
for j=1:10
    fprintf(fid,'%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n',j,actual.all(j,:),control.all(j,:));
end
disp(mean([actual.all control.all]));
end
