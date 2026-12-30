function demo_gdnmf()
%DEMO_GDNMF Run a small example from a fresh checkout. No data download.
setup_gdnmf();
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(31,'twister');
K=5; n=300; y=randi(K,1,n);
B=rand(100,K).^4;
X=B(:,y)+.24*rand(100,n);
idx=randperm(n,ceil(n/10));
o=gdnmf_v18_config(X,K);
o.seed=7;
a=gdnmf_pretrain(X,o);
fprintf('Mode             ACC     NMI  Purity     Initial loss -> Final loss\n');
for mode={'unsupervised','semi-supervised'}
    J=idx;
    if strcmp(mode{1},'unsupervised'), J=[]; end
    [H,model]=gdnmf_paper(X,J,y(J),K,o,a);
    scores=gdnmf_evaluate(H,y,K,10,1,idx);
    fprintf('%-15s %5.3f  %5.3f   %5.3f     %10.3f -> %.3f\n', ...
        mode{1},scores,model.history(1,1),model.history(end,1));
end
end
