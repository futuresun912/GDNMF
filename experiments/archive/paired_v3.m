function paired_v3(id,part,folder,out,seeds)
%PAIRED_V3 Compare shared starts, objective, architecture and head updates.
if nargin<3, folder='data'; end
if nargin<4, out='v3_runs'; end
if nargin<5
    if strcmp(part,'main'), seeds=1:5;
    elseif strcmp(part,'core'), seeds=4:5;
    elseif any(strcmp(part,{'subset','ratio'})), seeds=1:2;
    else, seeds=1:3; end
end
switch part
case 'main', models={'unsup','soft','start0','start10'};
case 'core', models={'loss_only'}; % complete the five main splits
case 'control', models={'loss_only','start_only','tied','joint_gd'};
case 'structure', models={'basis','feature','linear','deep','layer1','d1','d3'};
case 'core_structure', models={'basis','feature','linear','deep','tied','layer1'};
case 'hierarchy', models={'unsup_layer1'};
case 'depth', models={'d4','d5'};
case 'ratio', models={'soft','tied'};
case 'subset', models={'soft','linear','deep'};
otherwise, error('Unknown part.');
end
if ~exist(out,'dir'), mkdir(out); end
s=load(fullfile(folder,[id '.mat'])); X=s.X; y=s.y; K=max(y); n=numel(y);
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(fullfile(out,[id '_' part '.csv']),'w'); assert(fid>=0);
closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,['data,part,model,seed,classes,n,rank,labels,excluded,dict_s,guide_s,fit_s,score_s,steps,' ...
    'loss0,loss1,recon0,recon1,super0,super1,repeat,acc,nmi,purity,free_acc,free_nmi,free_purity\n']);
counts=K; rates=1;
if strcmp(part,'subset')
    assert(K>=60); counts=10:10:60; rng(1701,'twister'); order=randperm(K);
elseif strcmp(part,'ratio')
    rates=2:4; % the 10% pairs are already in main and control
end
for k=counts
    if strcmp(part,'subset')
        [keep,ynew]=ismember(s.y,order(1:k)); y=ynew(keep); X=s.X(:,keep); n=numel(y); K=k;
    end
    o=gdnmf_v3_config(X,K,id);
    if any(strcmp(part,{'core','core_structure','hierarchy'})), o.balance=0; end
    timer=tic; d=gdnmf_dictionary(X,K,o); dict_s=toc(timer);
    for seed=seeds
        rng(91000+seed,'twister'); p=randperm(n); o.seed=101000+seed;
        for rate=rates
            J=p(1:ceil(n*rate/10));
            timer=tic; H1=gdnmf_codes(d,J,y(J),o); guide_s=toc(timer);
            for j=1:numel(models)
                model=models{j}; a=o; idx=J; H=H1; init_s=guide_s; q=numel(J);
                switch model
                case {'unsup','start0','unsup_layer1'}, idx=[]; H=d.H; init_s=0; q=0;
                case 'loss_only', H=d.H; init_s=0;
                case 'start_only', idx=[];
                case 'tied', a.tie=true;
                case 'joint_gd', a.head_steps=0;
                case 'basis', a.right=1;
                case 'feature', a.left=1;
                case 'linear', a.branch='shallow';
                case 'deep', a.branch='deep';
                case 'd1', a.left=1; a.right=1;
                case 'd3', a.left=3; a.right=3;
                case 'd4', a.left=4; a.right=4;
                case 'd5', a.left=5; a.right=5;
                end
                fit_s=0; steps=0; loss=nan(1,6);
                if ~any(strcmp(model,{'start0','start10'}))
                    timer=tic;
                    [H,m]=gdnmf_refine(X,H,idx,y(idx),K,a); fit_s=toc(timer);
                    assert(all(isfinite(m.history(:))) && all(diff(m.history(:,1))<=0));
                    if any(strcmp(model,{'layer1','unsup_layer1'})), H=m.G1; end
                    steps=size(m.history,1)-1; loss=reshape(m.history([1 end],:),1,6);
                    clear m
                end
                assert(all(isfinite(H(:))) && all(H(:)>=0));
                timer=tic; [sc,b]=gdnmf_evaluate(H,y,K,10,111000+seed,J); score_s=toc(timer);
                for t=1:10
                    fprintf(fid,['%s,%s,%s,%d,%d,%d,%d,%d,%d,' repmat('%.12g,',1,11) ...
                        '%d' repmat(',%.12g',1,6) '\n'],id,part,model,seed,K,n,size(H,1),q, ...
                        numel(J),dict_s,init_s,fit_s,score_s,steps,loss,t,b.all(t,:),b.unlabeled(t,:));
                end
                fprintf('%s %s %d %.4f %.4f %.4f free %.4f fit %.2f eval %.2f\n', ...
                    id,model,seed,sc,mean(b.unlabeled(:,1)),fit_s,score_s);
                if exist('OCTAVE_VERSION','builtin'), fflush(fid); fflush(stdout); end
            end
        end
    end
end
end
