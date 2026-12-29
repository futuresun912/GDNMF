function test_paired_reuse()
%TEST_PAIRED_REUSE Exact per-seed parity for fit and evaluation reuse.
s=rng; guard=onCleanup(@()rng(s)); %#ok<NASGU>
root=tempname; mkdir(root); tidy=onCleanup(@()rmdir(root,'s')); %#ok<NASGU>
rng(82301,'twister');
X=single(rand(28,80)+.01); y=repmat(1:4,1,20); K=4;
o=gdnmf_v15_config(X,K);
a=gdnmf_pretrain(X,o); J=1:8;
[~,~,first]=v11_common_steps(X,J,y(J),K,o,a);
[~,m]=gdnmf_paper(X,J,y(J),K,o,a);
assert(isequaln(first.model,m));
early=o; early.tol=2;
[~,~,first]=v11_common_steps(X,J,y(J),K,early,a);
assert(isempty(first));
blocks={'dual','sync'};
models={{'semi','basis'},{'semi','fixed_left','fixed_right','fixed_both'}};
for cfg={o,early}
    b=cfg{1};
    for reuse=[false true]
        b.reuse_full=reuse;
        out=fullfile(root,num2str(reuse));
        if ~exist(out,'dir'), mkdir(out); end
        gdnmf_paired_trials('test',X,y,K,b,out,612:613,blocks,models);
    end
    for block=blocks
        for seed=612:613
            path=sprintf('test_%s_%d.csv',block{1},seed);
            lines=cell(1,2); traces=cell(1,2);
            for j=1:2
                out=fullfile(root,num2str(j-1));
                traces{j}=fileread(fullfile(out,'traces',path));
                rows=strsplit(strtrim(fileread(fullfile(out,path))),sprintf('\n'));
                fields=cellfun(@(r)strsplit(r,','),rows,'UniformOutput',false);
                values=vertcat(fields{:});
                % Exclude the measured time columns only.
                times={'setup_s','pre_s','pre_cpu','fit_s','fit_cpu','eval_s'};
                lines{j}=values(:,~ismember(values(1,:),times));
            end
            assert(isequal(lines{1},lines{2}) && isequal(traces{1},traces{2}));
        end
    end
    blocks=fliplr(blocks); models=fliplr(models);
end
fprintf('Paired reuse passed exact fit, stopping, trace and clustering checks.\n');
end
