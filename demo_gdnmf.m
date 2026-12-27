function demo_gdnmf()
%DEMO_GDNMF Self-contained illustration with no toolbox or download.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(31,'twister');
K=5; n=300; y=randi(K,1,n);
B=rand(100,K).^4;
X=B(:,y)+.24*rand(100,n);
idx=randperm(n,ceil(n/10));
for how={'random','graph'}
    opts=struct('init',how{1},'seed',7,'alpha',1,'decay_rate',.4);
    [H,model]=gdnmf_fit(X,idx,y(idx),K,opts);
    [score,info]=gdnmf_evaluate(H,y,K,10,1,idx);
    fprintf('%s  loss %.3f -> %.3f in %d steps\n',how{1}, ...
        model.history(1,1),model.history(end,1),numel(model.steps));
    fprintf('             ACC     NMI    Purity\n');
    fprintf('all        %6.4f  %6.4f  %6.4f\n',score);
    fprintf('unlabeled  %6.4f  %6.4f  %6.4f\n',mean(info.unlabeled,1));
end
end
