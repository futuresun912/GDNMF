function paired_v4(id,part,folder,out,seeds)
%PAIRED_V4 Fixed split, training and k-means seeds for each comparison.
if nargin<3, folder='data'; end
if nargin<4, out='v4_runs'; end
if nargin<5
    if strcmp(part,'main'), seeds=1:5;
    elseif strcmp(part,'subset'), seeds=1:2;
    else, seeds=1:3; end
end
if ~exist(out,'dir'), mkdir(out); end
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,[id '.mat'])); counts=max(s.y); rates=1;
switch part
case 'main'
    models={'start0','unsup','loss_only','start10','guided'};
case 'v3'
    models={'v3'};
case 'structure'
    models={'basis','feature','linear','deep','tied','d1','d3','d4','d5'};
case 'subset'
    assert(counts>=60); counts=10:10:60; rng(4907,'twister'); order=randperm(max(s.y));
    models={'loss_only','linear','deep'};
case 'ratio'
    rates=2:4; models={'loss_only','tied'};
otherwise
    error('Unknown study.');
end
fid=fopen(fullfile(out,[id '_' part '.csv']),'w'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['data,part,model,seed,classes,n,rank,budget,labels,dict_s,guide_s,fit_s,score_s,steps,' ...
    'loss0,loss1,recon0,recon1,super0,super1,predict,mse,abstain,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
for K=counts
    X=s.X; y=s.y;
    if strcmp(part,'subset')
        [keep,ynew]=ismember(y,order(1:K)); y=ynew(keep); X=X(:,keep);
    end
    n=numel(y);
    if strcmp(part,'v3')
        o=gdnmf_v3_config(X,K,id); timer=tic; d=gdnmf_dictionary(X,K,o);
    else
        o=gdnmf_v4_config(X,K,id); timer=tic; d=gdnmf_anchors(X,K,o);
    end
    dict_s=toc(timer);
    for seed=seeds
        rng(121000+seed,'twister'); p=randperm(n); o.seed=131000+seed;
        for rate=rates
            q=ceil(n*rate/10); J=p(1:q); free=p(q+1:end);
            if any(strcmp(part,{'main','v3'}))
                timer=tic; H1=gdnmf_codes(d,J,y(J),o); guide_s=toc(timer);
            end
            for j=1:numel(models)
                model=models{j}; a=o; idx=J; H=d.H; init_s=0;
                switch model
                case {'unsup','start0'}, idx=[];
                case {'guided','start10','v3'}, H=H1; init_s=guide_s;
                case 'tied', a.tie=true;
                case 'basis', a.right=1;
                case 'feature', a.left=1;
                case 'linear', a.branch='shallow';
                case 'deep', a.branch='deep';
                case {'d1','d3','d4','d5'}, a.left=str2double(model(2)); a.right=a.left;
                end
                if ~any(strcmp(model,{'guided','start10','v3'})), a.balance=0; end
                fit_s=0; steps=0; loss=nan(1,6); head=nan(1,3);
                if ~any(strcmp(model,{'start0','start10'}))
                    timer=tic; [H,m]=gdnmf_refine(X,H,idx,y(idx),K,a); fit_s=toc(timer);
                    assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
                    steps=size(m.history,1)-1; loss=reshape(m.history([1 end],:),1,6);
                    if ~isempty(idx)
                        [pred,S]=gdnmf_predict(m,free);
                        R=double(S)-full(sparse(y(free),1:numel(free),1,K,numel(free)));
                        head=[mean(pred==y(free)),sum(R(:).^2)/numel(free),mean(pred==0)];
                    end
                end
                names={model}; codes={H};
                if strcmp(part,'main') && any(strcmp(model,{'loss_only','unsup','guided'}))
                    names{2}=[model '_layer1']; codes{2}=m.G1;
                end
                for h=1:numel(names)
                    H=codes{h};
                    assert(all(isfinite(H(:))) && all(H(:)>=0));
                    timer=tic; [sc,b]=gdnmf_evaluate(H,y,K,10,141000+seed,J,96); score_s=toc(timer);
                    for t=1:10
                        fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%d,%d,' repmat('%.12g,',1,14) ...
                            '%d' repmat(',%.12g',1,6) '\n'],id,part,names{h},seed,K,n,size(H,1),10*rate, ...
                            numel(idx),dict_s,init_s,fit_s,score_s,steps,loss,head,t,b.all(t,:),b.unlabeled(t,:));
                    end
                    fprintf('%s %s %d %.4f %.4f %.4f fit %.2f eval %.2f\n',id,names{h},seed,sc,fit_s,score_s);
                    if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
                end
            end
        end
    end
end
end
