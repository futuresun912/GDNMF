function check_compact(folder)
%CHECK_COMPACT Compare full representations on two real benchmarks.
if nargin<1, folder='data'; end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
for key={'O','P27'}
    id=key{1}; s=load(fullfile(folder,[id '.mat']));
    X=s.X; K=max(s.y); n=numel(s.y);
    rng(151092,'twister'); p=randperm(n); J=p(1:ceil(.1*n));
    o=gdnmf_v6_config('fast'); o.seed=161092; o.compact=false;
    a=gdnmf_pretrain(X,o);
    [G,b]=gdnmf_paper(X,J,s.y(J),K,o,a);
    o.compact=true;
    [H,m]=gdnmf_paper(X,J,s.y(J),K,o,a);
    assert(isequal(G,H) && isequal(b.G1,m.G1));
    errorMax=max(abs(m.history(:)-b.history(:))./max(1,b.history(:)));
    assert(errorMax<1e-10);
    fprintf('%s exact G1 and H, scaled history error %.3g\n',id,errorMax);
end
end
