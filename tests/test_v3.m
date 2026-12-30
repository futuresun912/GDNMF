function test_v3()
%TEST_V3 Independent loss checks, matched starts and label isolation.
old=rng; guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(42,'twister'); X=.03+rand(24,58); K=4;
J=[27 13 11 2 46 49 31 8 19 54]; y=[3 2 1 3 1 3 2 1 1 3];
initial=rng;
for prec={'double','single'}
    o=gdnmf_v3_config(X,K); o.precision=prec{1}; o.max_iter=4; o.tol=0;
    assert(o.balance==0);
    o.balance=.8;
    d=gdnmf_dictionary(X,K,o);
    assert(isequal(rng,initial) && isequal(d.H,gdnmf_codes(d,[],[],o)));
    assert(all(isfinite(d.H(:))) && all(d.H(:)>=0));
    a=o; a.balance=0;
    assert(isequal(d.H,gdnmf_codes(d,J,y,a)));
    [~,lossOnly]=gdnmf_v3(X,J,y,K,a);
    assert(isequal(lossOnly.init,d.H) && lossOnly.history(1,3)>0);
    a=o; a.alpha=0;
    assert(isequal(gdnmf_v3(X,J,y,K,a),gdnmf_v3(X,[],[],K,o)));
    H0=gdnmf_codes(d,J,y,o);
    assert(~isequal(H0,d.H) && isequal(H0,gdnmf_codes(d,J',y',o)));
    mask=false(1,size(X,2)); mask(J)=true; [Js,order]=sort(J);
    assert(isequal(gdnmf_v3(X,mask,y(order),K,o),gdnmf_v3(X,Js,y(order),K,o)));
    % A simultaneous permutation must only permute the output in this
    % deterministic farthest-first configuration, up to roundoff.
    p=[2:2:size(X,2) 1:2:size(X,2)];
    e=gdnmf_dictionary(X(:,p),K,o);
    assert(norm(d.H(:,p)-e.H,'fro')<200*eps(o.precision)*norm(d.H,'fro'));
    for branch={'both','deep','shallow'}
        a=o; a.branch=branch{1};
        for tie=[false true]
            a.tie=tie;
            [H,m]=gdnmf_refine(X,H0,J,y,K,a);
            assert(isequal(rng,initial) && all(diff(m.history(:,1))<=0));
            assert(all(isfinite(H(:))) && all(H(:)>=0));
            Y=cast(full(sparse(y,1:numel(J),1,K,numel(J))),a.precision);
            [loss,~,c]=gdnmf_objective(m.params,cast(X,a.precision),J,Y,a.alpha);
            assert(isequal([loss c.reconstruction c.supervision],m.history(end,:)));
            if tie, assert(isequal(H(:,J(1)),H(:,J(4)))); end
            % Check the supervised residual and the exact first iterate after
            % two joint multiplicative steps on the training subset.
            b=a; b.max_iter=1;
            [~,first]=gdnmf_refine(X,H0,J,y,K,b);
            assert(first.history(end,3)<=first.history(1,3)+1e-6);
            assert(isequal(m.history(1:2,:),first.history));
        end
    end
    a=o; a.map='partial'; a.compress=true; a.banks=3;
    h=gdnmf_v3(X,J,y,K,a);
    assert(isequal(h,gdnmf_v3(X,J,y,K,a)) && isequal(initial,rng));
    z=gdnmf_dictionary(ones(size(X)),K,a);
    assert(norm(diff(z.H,1,2),'fro')<5e-5);
end
must_fail(@()gdnmf_codes(d,[1 1],[1 2],o));
must_fail(@()gdnmf_codes(d,J,[y 1],o));
must_fail(@()gdnmf_dictionary(-X,K,o));
bad=o; bad.head_steps=-1; must_fail(@()gdnmf_refine(X,d.H,J,y,K,bad));
bad=o; bad.ridge=0; must_fail(@()gdnmf_codes(d,J,y,bad));
assert(isequal(initial,rng));
fprintf('V3 tests passed for both precisions, train-only guidance and all heads.\n');
end

function must_fail(f)
caught=false;
try
    f();
catch
    caught=true;
end
assert(caught,'Expected an input validation error.');
end
