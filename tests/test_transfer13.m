function test_transfer13()
%TEST_TRANSFER13 Stable comparison for blocked bounded cosine transport.
state=rng;guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(13129,'twister');
J=[1 8 4 2 20 21 22 23];
pool=gdnmf_reference_groups([1 1 1 1 2 2 2 2],1);
for prec={'single','double'}
    T=prec{1}; r=12; n=37;
    v=randn(r,numel(J),T);
    for dense=[true false]
        if dense
            H=rand(r,n,T);G=rand(6,n,T);
        else
            H=randn(r,n,T);G=randn(6,n,T);
        end
        H(:,1:2)=0;G(:,3)=0;
        for beta=[8 35 150 220]
            for w=[0 .25 1]
                args={H,J,v,beta,7,G,w,[]};
                stable=gdnmf_transfer(args{:});
                fast=gdnmf_transfer(args{:},true);
                assert(all(isfinite(fast(:))));
                assert(norm(fast-stable,'fro')<150*eps(T)*max(1,norm(stable,'fro')));
                if beta>150 || (beta>35 && ~dense), assert(isequal(fast,stable)); end
            end
        end
        for u={v*1e-16,v*1e25,0*v}
            args={H,J,u{1},8,3,G,.25,[]};
            assert(isequal(gdnmf_transfer(args{:}),gdnmf_transfer(args{:},true)));
        end
        args={H,J,v,8,7,G,.25,pool};
        assert(isequal(gdnmf_transfer(args{:}),gdnmf_transfer(args{:},true)));
    end
end
fprintf('V13 blocked softmax and fallback tests passed.\n');
end
