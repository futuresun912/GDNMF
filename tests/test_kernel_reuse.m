function test_kernel_reuse()
%TEST_KERNEL_REUSE Distinguish actual reuse from exact recomputation.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(81,'twister');
for p={'single','double'}
    kind=p{1}; n=275;
    M=struct('branch','both','H',rand(5,n,kind),'U',rand(3,4,kind), ...
        'V',rand(3,5,kind),'R',{{rand(4,5,kind)}},'filter_view','residual', ...
        'filter_gain',2,'stationary',true,'filter_limit',4096);
    idx=1:11:n; g=randn(5,n,kind);
    c=struct('B',randn(3,numel(idx),kind),'ZR',{{rand(4,n,kind)}},'E',randn(7,n,kind));
    [z,s,w,raw]=gdnmf_code_direction(M,c,g,idx,[],[]);
    % No other term in this fixture uses E. Replace it to catch a caller
    % dropping the cached weights when only three outputs are requested.
    c.E=fliplr(c.E);
    [a,b,k]=gdnmf_code_direction(M,c,g,idx,[],[],[],raw);
    assert(isequal(a,z) && isequal(b,s) && isequal(k,w));
    [~,~,fresh]=gdnmf_code_direction(M,c,g,idx,[],[]);
    assert(~isequal(k,fresh));
    X=rand(24,48,kind); X(:,1:12)=0;
    J={[],13:18,27:32,13:18}; y={[],[1 2 3 1 2 3],[2 1 3 3 1 2],[3 2 1 2 1 3]};
    for o={gdnmf_v17_config(X,3),gdnmf_v18_config(X,3,'fast'),gdnmf_v18_config(X,3,'joint')}
        opts=o{1}; opts.precision=kind; assert(opts.stationary);
        start=gdnmf_pretrain(X,opts);
        [h,m]=gdnmf_paper(X,J,y,3,opts,start);
        for j=1:numel(J)
            [a,b]=gdnmf_paper(X,J{j},y{j},3,opts,start);
            assert(isequal(h{j},a) && isequaln(m{j},b));
        end
    end
end
fprintf('Kernel reuse passed raw weight routing and mixed-mask replay checks.\n');
end
