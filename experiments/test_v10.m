function test_v10()
%TEST_V10 Verify the new trials, matched starts and prior solver path.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(103,'twister');
K=4; J=[31 3 17 8 2 7 27]; y=[4 2 1 4 3 1 1];
X=.05+rand(36,57);
X=bsxfun(@rdivide,X,sqrt(sum(X.^2,1)));
B=X; B(:,1:19)=0;
o=gdnmf_v10_config(B,K);
assert(~o.root_warmup && ~o.contract_start && o.transfer_scale==100);
a=gdnmf_v10_config(X',K); assert(~a.fast_products && ~isfield(a,'transfer_scale'));
H=rand(6,57); H(:,7)=0;
v=rand(6,numel(J));
C=bsxfun(@rdivide,H,max(sqrt(sum(H.^2,1)),1e-8));
A=exp(10*(C(:,J)'*C));
ref=bsxfun(@minus,v,mean(v,1))*bsxfun(@rdivide,A,sum(A,1));
for b=[1 6 256]
    delta=gdnmf_transfer(H,J,v,10,b);
    assert(norm(delta-ref,'fro')<1e-12);
end
assert(all(isfinite(reshape(gdnmf_transfer(H,J,v,10000),[],1))));
for data={ones(size(X)),B,X}
    z=gdnmf_contract_start(data{1},H);
    assert(all(z(:)>=0 & isfinite(z(:))) && ~any(z(:,7)));
end
reject(@()gdnmf_v10_config(X,K,'bad'));
reject(@()gdnmf_transfer(H,J,v,0));
reject(@()gdnmf_transfer(H,J,v,10,0));
for prec={'single','double'}
    o=gdnmf_v10_config(X,K); o.precision=prec{1}; o.tol=0;
    assert(o.contract_start && o.fast_products && o.hals==1);
    before=rng; a=gdnmf_pretrain(X,o);
    [Z,m]=gdnmf_paper(X,J,y,K,o,a);
    assert(isequal(before,rng) && ~a.warm);
    assert(isequal(Z,gdnmf_paper(X,fliplr(J),fliplr(y),K,o,a)));
    swap=[2 4 1 3];
    assert(isequal(Z,gdnmf_paper(X,J,swap(y),K,o,a)));
    for profile={'local','mu','previous'}
        b=gdnmf_v10_config(X,K,profile{1}); b.precision=o.precision;
        [~,q]=gdnmf_paper(X,J,y,K,b,a);
        assert(isequal(q.init,m.init) && isequal(q.history(1,:),m.history(1,:)));
    end
    for branch={'shallow','both','deep'}
        b=o; b.branch=branch{1};
        for supervised=[false true]
            I=J; L=y;
            if ~supervised, I=[]; L=[]; end
            [R,q]=gdnmf_paper(X,I,L,K,b,a);
            assert(all(R(:)>=0 & isfinite(R(:))) && isequal(m.init,q.init));
            assert(all(q.encoder_loss<=q.history(1:end-1,1)));
            assert(all(q.history(2:end,1)<=q.encoder_loss));
            slow=b; slow.fast_products=false;
            [T,t]=gdnmf_paper(X,I,L,K,slow,a);
            assert(isequal(T,R) && isequal(t.history,q.history));
            if strcmp(branch{1},'deep'), continue; end
            % Check the cached decoder update against a separate HALS pass.
            I=q.idx;
            Y=zeros(0,0,o.precision);
            if supervised
                [~,ord]=sort(J);
                Y=cast(full(sparse(y(ord),1:numel(J),1,K,numel(J))),o.precision);
            end
            D=cast(X,o.precision);
            [~,~,cache]=gdnmf_objective(q.params,D,I,Y,q.opts.alpha,[],true);
            [~,~,~,N]=gdnmf_objective(q.params,D,I,Y,q.opts.alpha,cache,true,true);
            [W,info]=gdnmf_polish_decoder(D,q,1);
            assert(info.accepted && norm(double(N.W-W),'fro')<1e-5*max(1,norm(double(W),'fro')));
        end
    end
    for f={'hals','transfer_scale','fast_products','contract_start'}
        b=o; b.(f{1})=-1;
        reject(@()gdnmf_paper(X,J,y,K,b,a));
    end
    b=o; b.balance_start=true; reject(@()gdnmf_paper(X,J,y,K,b,a));
    b=o; b.hals=.5; reject(@()gdnmf_paper(X,J,y,K,b,a));
end
fprintf('V10 tests passed for transport, starts, cached chains and HALS.\n');
end

function reject(f)
failed=false;
try, f(); catch, failed=true; end
assert(failed,'Expected the invalid configuration to be rejected.');
end
