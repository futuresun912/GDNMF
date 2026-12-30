function test_v4()
%TEST_V4 Matched starts, class renaming, compact labels and fast paths.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(3701,'twister');
X=.03+rand(21,55); K=5; n=size(X,2);
J=[39 7 21 16 9 1 51 5 43]; y=[4 5 2 4 2 5 5 4 2];
perm=[5 4 1 3 2]; % moves the two unobserved classes as well
[ids,vocab]=gdnmf_observed(J,y,K);
assert(isequal(vocab(:)',[5 4 2 1 3]) && isequal(vocab(ids),y(:)));
mask=false(1,n); mask(J)=true; [~,order]=sort(J);
Y=full(sparse(y,1:numel(y),1,K,numel(y)));
images=rand(1024,16);
initial=rng;
for precision={'single','double'}
    p=precision{1}; o=gdnmf_v4_config(X,K);
    o.precision=p; o.max_iter=3; o.tol=0; o.balance=.8;
    assert(o.separate && o.exact_left);
    for embedding={'raw','compact','anchor'}
        o.embedding=embedding{1};
        d=gdnmf_anchors(X,K,o);
        if strcmp(o.embedding,'raw'), assert(size(d.H,1)==o.rank);
        else, assert(size(d.H,1)==K); end
        assert(isa(d.H,p) && all(d.H(:)>=0) && all(isfinite(d.H(:))));
        if strcmp(o.embedding,'anchor')
            close_enough(sum(d.H.^2,1),ones(1,n),p);
        end
        H0=gdnmf_codes(d,J,y,o);
        assert(isequal(H0,gdnmf_codes(d,J(order)',y(order)',o)));
        assert(isequal(H0,gdnmf_codes(d,J,perm(y),o)));
        assert(size(H0,1)==size(d.H,1)+K);
        close_enough(H0(1:end-K,:)*sqrt(1+o.balance^2),d.H,p);
        assert(~any(any(H0(end-1:end,:)))); % no observed targets for these rows
        a=o; a.balance=0;
        assert(isequal(d.H,gdnmf_codes(d,J,y,a),gdnmf_codes(d,[],[],o)));
        [Hu,mu]=gdnmf_v4(X,[],[],K,o);
        a=o; a.alpha=0;
        [Hz,mz]=gdnmf_v4(X,J,y,K,a);
        assert(isequal(Hz,Hu) && isempty(mz.idx) && isequal(mu.init,mz.init,d.H));
        assert(all(mz.history(:,3)==0));
        must_fail(@()gdnmf_predict(mu));
        % The cached and one-call paths get the same compact supervision.
        [H,m]=gdnmf_v4(X,J,y,K,o);
        [Hc,mc]=gdnmf_refine(X,H0,J,y,K,o);
        assert(isequal(H,Hc) && isequal(m.init,H0) && isequal(m.history,mc.history));
        [multi,mmulti]=gdnmf_v4(X,{J,mask,[]},{y,y(order),[]},K,o);
        assert(isequal(multi{1},H) && isequal(multi{3},Hu));
        assert(isequal(mmulti{1}.history,m.history) && isempty(mmulti{3}.idx));
        [~,mm]=gdnmf_v4(X,mask,y(order),K,o);
        assert(isequal(mm.init,H0) && isequal(multi{2},mm.params.H));
        for branch={'both','deep','shallow'}
            a=o; a.branch=branch{1};
            [H,m]=gdnmf_refine(X,H0,J,y,K,a);
            [Hr,mr]=gdnmf_v4(X,J,perm(y),K,a);
            assert(isequal(H,Hr) && isequal(mr.init,m.init) && isequal(m.history,mr.history));
            assert(all(diff(m.history(:,1))<=0) && all(isfinite(H(:))) && all(H(:)>=0));
            [h,S]=gdnmf_predict(m); [hr,Sr]=gdnmf_predict(mr);
            assert(isequal(S,Sr(perm,:)) && ~any(any(S([1 3],:))));
            map=[0 perm]; assert(isequal(hr,map(h+1)));
            I=[8 6 34]; [hI,SI]=gdnmf_predict(m,I);
            assert(isequal(hI,h(I))); close_enough(SI,S(:,I),p);
            % The returned heads are in the original vocabulary.
            [f,~,c]=gdnmf_objective(m.params,cast(X,p),J,cast(Y,p),o.alpha);
            close_enough([f c.reconstruction c.supervision],m.history(end,:),p);
            close_enough(.5*o.alpha*norm(double(S(:,J))-Y,'fro')^2,c.supervision,p);
        end
        a=o; a.max_iter=0; [~,fullModel]=gdnmf_refine(X,H0,J,y,K,a);
        a.left=1; [~,feature]=gdnmf_refine(X,H0,J,y,K,a);
        [~,~,c]=gdnmf_objective(fullModel.params,cast(X,p),J,cast(Y,p),a.alpha);
        [~,~,b]=gdnmf_objective(feature.params,cast(X,p),J,cast(Y,p),a.alpha);
        close_enough(c.E,b.E,p); close_enough(c.B,b.B,p);
        assert(isequal(fullModel.params.L{1},eye(size(H0,1),p)));
    end
    % Grouped Lloyd sums, including empty clusters and mirror features.
    a=gdnmf_v4_config(images,K,'O'); a.precision=p; a.lloyd=3;
    for data={images,ones(size(images))}
        a.fast=false; d=gdnmf_dictionary(data{1},K,a);
        a.fast=true; e=gdnmf_dictionary(data{1},K,a);
        close_enough(d.H,e.H,p); close_enough(d.Z,e.Z,p);
    end
    % Both a capped-out cache and a sufficient one preserve the seed stream.
    labels=1+mod(0:n-1,K); input=cast(X,p);
    [s,b,z]=gdnmf_evaluate(input,labels,K,4,145,J);
    for budget=[1e-6 1]
        [t,c,w]=gdnmf_evaluate(input,labels,K,4,145,J,budget);
        assert(isequal(s,t) && isequal(b,c) && isequal(z,w));
    end
    assert(isequal(rng,initial));
end
% Zero and tied maxima both abstain. Unique winners retain their class.
m.idx=1; m.params.branch='shallow'; m.params.H=eye(4);
m.params.V=[1 0 3 0;1 0 2 1;0 0 1 2];
[ids,S,P]=gdnmf_predict(m);
assert(isequal(ids,[0 0 1 3]));
assert(isequal(P(:,1),[.5;.5;0]) && all(P(:,2)==1/3));
assert(isequal(P(:,3:4),[1 0;0 0;0 1]) && isequal(S,m.params.V));
m.params.H=eye(2); m.params.V=[1e28 0;1e28 1e28];
[~,~,P]=gdnmf_predict(m);
assert(isequal(P,[.5 0;.5 1]));
m.params.H=eye(4);
m.params.V=[1 0 1 1]; assert(isequal(gdnmf_predict(m),[1 0 1 1]));
must_fail(@()gdnmf_predict(m,5));
must_fail(@()gdnmf_v4(X,{J,[]},{y},K,o));
must_fail(@()gdnmf_v4(X,[1 1],[1 2],K,o));
must_fail(@()gdnmf_evaluate(X,labels,K,1,1,J,-1));
assert(isequal(rng,initial));
fprintf('V4 tests passed for class invariance, both precisions, ablations and caches.\n');
end

function close_enough(A,B,p)
assert(isequal(size(A),size(B)));
a=double(A(:)); b=double(B(:));
assert(norm(a-b)<=128*eps(p)*max(1,norm(b)));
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
