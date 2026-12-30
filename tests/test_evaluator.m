function test_evaluator()
%TEST_EVALUATOR Exercise exact parity with the full evaluation path.
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(312321,'twister');
for t=1:24
    n=120+t; K=9+mod(t,11); p=16;
    switch mod(t,8)
    case 0, X=rand(p,n);
    case 1, X=single(round(rand(p,n)));
    case 2, X=zeros(p,n);
    case 3, X=round(3*rand(p,n));
    case 4, X=rand(p,6); X=X(:,mod(1:n,6)+1);
    case 5, X=rand(p,K); X=X(:,mod(1:n,K)+1)+eps*rand(p,n);
    case 6, X=rand(p,n); X(X>.5)=0; X=sparse(X);
    case 7, X=rand(p,n); K=1+(t==7)*(n-1);
    end
    y=randi(K,n,1); mask=rand(n,1)>.2;
    if mod(t,5)==0, mask(:)=true; end
    if mod(t,7)==0, mask(:)=false; end
    check_equal(X,y,K,t,mask,64*mod(floor(t/8),2));
end
% Real-valued overlapping groups exercise subsequent moving-center updates.
X=rand(24,900); y=randi(48,900,1);
check_equal(X,y,48,47,1:90,64);
check_equal(X,y,48,48,[],0);
bad=ones(48,2);
failed=false;
try, gdnmf_evaluate(X,y,48,2,9,[],0,true,bad); catch, failed=true; end
assert(failed);
fprintf('Evaluation tests passed for dense, sparse, tied and missing-class cases.\n');
end

function check_equal(X,y,K,t,idx,mb)
state=rng;
[a,r,z]=gdnmf_evaluate(X,y,K,2,17000+t,idx,mb,false);
[b,s,w]=gdnmf_evaluate(X,y,K,2,17000+t,idx,mb);
[c,t,v]=gdnmf_evaluate(X,y,K,2,91000+t,idx,0,true,r.centers);
assert(isequaln(c,b) && isequaln(t,r) && isequal(v,z));
assert(isequaln(a,b) && isequaln(r,s) && isequal(z,w) && isequal(rng,state));
end
