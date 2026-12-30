function test_centers_only()
%TEST_CENTERS_ONLY Match ordinary starts and replayed clustering exactly.
state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
rng(19019,'twister');
X=randn(11,75);
samples={X,single(X),round(X),sparse(round(X)),ones(4,35),X(:,1)};
K=[10 13 8 6 35 1];
for j=1:numel(samples)
    H=samples{j}; n=size(H,2); k=K(j);
    y=randi(k,1,n); idx=1:5:n;
    for fast=[false true]
        for mb=[0 96]
            seed=170000+j;
            before=rng;
            [scores,d,pred]=gdnmf_evaluate(H,y,k,3,seed,idx,mb,fast);
            [s,d2]=gdnmf_evaluate(H,y,k,3,seed,idx,mb,fast,[],false);
            assert(isequaln(d,d2) && isequal(scores,s));
            [s,ids,p]=gdnmf_evaluate(H,[],k,3,seed,[],mb,fast,[],true);
            assert(isempty(s) && isempty(p) && isequal(fieldnames(ids),{'centers'}));
            assert(isequal(ids.centers,d.centers));
            [r,replay,labels]=gdnmf_evaluate(H,y,k,3,44,idx,0,fast,ids.centers);
            assert(isequal(scores,r) && isequaln(d,replay) && isequal(pred,labels));
            assert(isequal(before,rng));
        end
    end
end
% Degenerate ties can exhaust the distinct observations.
[~,ties]=gdnmf_evaluate(ones(3,35),[],7,[],[],[],[],[],[],true);
[~,ref]=gdnmf_evaluate(ones(3,35),ones(1,35),7);
assert(isequal(ties.centers,ref.centers));
draw=@(y,idx,centers,flag)gdnmf_evaluate(X,y,5,2,19,idx,0,true,centers,flag);
for value={2,-1,nan,inf,[true false],'yes'}
    must_fail(@()draw([],[],[],value{1}));
end
must_fail(@()draw([],[],[],false));
must_fail(@()draw(ones(1,75),[],[],true));
must_fail(@()draw([],1:5,[],true));
must_fail(@()draw([],[],repmat((1:5)',1,2),true));
fprintf('Center-only seeding, full scoring, replay, RNG and argument checks passed.\n');
end

function must_fail(f)
failed=false;
try
    f();
catch
    failed=true;
end
assert(failed,'Expected invalid inputs to fail.');
end
