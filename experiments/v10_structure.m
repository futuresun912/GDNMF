function v10_structure(folder,out,seeds,version)
%V10_STRUCTURE CMUPIE branch and paired depth checks for Figure 3.
% Use v10_structure('data','structure11',221:226,11) for V11.
% Each seed defines nested class subsets. Retain the input column order.
% The full model at 68 classes is also the depth-two reference.
if nargin<1, folder='data'; end
if nargin<2, out='structure'; end
if nargin<3, seeds=201:206; end
if nargin<4, version=10; end
switch version
case 10, configure=@gdnmf_v10_config;
case 11, configure=@gdnmf_v11_config;
otherwise, error('Expected solver version 10 or 11.');
end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,'P27.mat')); labels=s.y(:)';
assert(isequal(size(s.X),[1024 2856]) && isequal(unique(labels),1:68));
for seed=seeds
    rng(191000+seed,'twister'); classes=randperm(68);
    path=fullfile(out,sprintf('P27_%03d.csv',seed));
    fid=fopen(path,'w'); assert(fid>=0); file=onCleanup(@()fclose(fid));
    fprintf(fid,['dataset,classes,model,seed,n,q,class_ids,mask,depth,rank,alpha,decay,' ...
        'initial,loss,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
    for K=[20 30 40 50 60 68]
        ids=sort(classes(1:K));
        [keep,local]=ismember(labels,ids);
        X=s.X(:,keep); y=local(keep); n=size(X,2);
        assert(n==42*K);
        rng(151000+seed,'twister'); perm=randperm(n); J=perm(1:ceil(.1*n));
        classIDs=sprintf('%d-',ids); mask=sprintf('%d-',J);
        o=configure(X,K); o.seed=161000+seed;
        names={'shallow','deep','full'};
        if K==68
            assert(all(keep) && isequal(y,labels));
            a=prefixes(X,o);
            names=[names,{'depth1','depth3','depth4','depth5'}];
        else
            a=gdnmf_pretrain(X,o);
        end
        assert(~a.warm);
        for item=names
            name=item{1}; b=o;
            if any(strcmp(name,{'shallow','deep'}))
                b.branch=name;
            elseif strncmp(name,'depth',5)
                b.left=str2double(name(6:end)); b.right=b.left;
            end
            [H,m]=gdnmf_paper(X,J,y(J),K,b,a);
            if strcmp(name,'shallow'), initial=m.init; end
            if b.right==2, assert(isequal(m.init,initial)); end
            h=m.history;
            assert(all(isfinite(H(:))) && all(H(:)>=0));
            assert(all(isfinite(h(:))) && all(diff(h(:,1))<=0));
            [v,r]=gdnmf_evaluate(H,y,K,10,171000+seed,J,96);
            for t=1:10
                fprintf(fid,['P27,%d,%s,%d,%d,%d,%s,%s,%d,%d,%g,%g,%.12g,%.12g,%d' ...
                    repmat(',%.12g',1,6) '\n'],K,name,seed,n,numel(J),classIDs(1:end-1), ...
                    mask(1:end-1),b.right,size(H,1),b.alpha,b.decay_rate,h(1,1),h(end,1), ...
                    t,r.all(t,:),r.unlabeled(t,:));
            end
            fprintf('P27 %d K=%d %s %.4f %.4f %.4f\n',seed,K,name,v);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
            clear m
        end
    end
    clear file
end
end

function a=prefixes(X,o)
% Pretraining draws all left factors before the right factors. Growing
% both chains at once would change the start of the depth-two right fit.
% Grow the right chain with left depth two, then append the independent
% left extension. Use the actual decay widths even when smaller than K.
assert(o.left==2 && o.right==2 && o.right_iter==o.pre_iter);
r=o; r.right=5; a=gdnmf_pretrain(X,r);
l=o; l.left=5; l.right=1; c=gdnmf_pretrain(X,l);
assert(isequal(a.F,c.F(1:2)) && isequal(a.G{1},c.G{1}) && isequal(a.S,c.S));
a.F=c.F; a.L=c.L; a.opts.left=5;
a.trace=[c.trace,a.trace(4:end)];
end
