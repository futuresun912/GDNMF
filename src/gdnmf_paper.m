function [H,m]=gdnmf_paper(X,idx,labels,K,o,a)
%GDNMF_PAPER Two-stage GDNMF and GD^2NMF (IJCAI 2023, Eqs. 7 and 10).
%   X is p by n. Supply only the q labels at idx. Without labels use [],[].
%   Use o=gdnmf_options(X,K) for V19. Omit o for the original profile.
%   An optional, label-free gdnmf_pretrain cache
%   must be computed on exactly X, in the same order and precision.
%   Supplying a fixes the initialization, including its pretraining seed.
%   Shorter prefixes of the two chains support paired ablations.
%   For V15 with a fixed seed use equally shaped cell arrays of masks
%   and labels to fit multiple models from one label-free start. H,m
%   then have the same cell shape. No memo survives this invocation.
if nargin<5, o=gdnmf_paper_config(); end
if nargin<6, a=[]; end
if ~iscell(idx) && ~iscell(labels)
    if nargout>1
        [H,m]=solve(X,idx,labels,K,o,a,[]);
    else
        H=solve(X,idx,labels,K,o,a,[]);
    end
    return
end
assert(iscell(idx) && iscell(labels) && isequal(size(idx),size(labels)) && ~isempty(idx), ...
    'Supply matching nonempty cells of masks and observed labels.');
assert(isfield(o,'recover_step') && o.calibrate && o.safeguard && o.accurate && ...
    o.balance_gradient && ~o.split_steps && strcmp(o.branch,'both'), ...
    'Batch fitting requires the calibrated V15 joint solver.');
if isempty(a), a=gdnmf_pretrain(X,o); end
H=cell(size(idx)); m=cell(size(idx)); memo=[];
for i=1:numel(idx)
    % Keep the cache local even when the first request has no labels.
    needKernel=isfield(o,'stationary') && o.stationary && ~isfield(memo,'initialKernel') && ...
        ((isfield(o,'predict_code') && o.predict_code) || ...
         ~isfield(o,'predict_chains') || ~o.predict_chains);
    if i<numel(idx) && (i==1 || (needKernel && ~isempty(idx{i})))
        [H{i},model,memo]=solve(X,idx{i},labels{i},K,o,a,memo);
        if nargout>1, m{i}=model; end
        clear model
    elseif nargout>1
        [H{i},m{i}]=solve(X,idx{i},labels{i},K,o,a,memo);
    else
        H{i}=solve(X,idx{i},labels{i},K,o,a,memo);
    end
end
end

function [H,m,memo]=solve(X,idx,labels,K,o,a,memo)
validateattributes(X,{'numeric'},{'2d','nonempty','real','finite','nonnegative','nonsparse'});
[p,n]=size(X);
for key={'calibrate','safeguard','accurate','flush_readouts','compact','balance_start','split_steps','freeze_left','freeze_right','balance_gradient', ...
        'fast_products','contract_start','local_only','row_tangent','stream_fit','stream_transfer'}
    if ~isfield(o,key{1}), o.(key{1})=false; end
    validateattributes(o.(key{1}),{'logical'},{'scalar'});
end
assert(~o.split_steps || o.safeguard,'Split steps require the readout safeguard.');
if o.balance_gradient
    assert(o.safeguard && ~o.split_steps, ...
        'Balanced directions require safeguarded joint updates.');
end
if ~isfield(o,'hals'), o.hals=0; end
validateattributes(o.hals,{'numeric'},{'scalar','finite','nonnegative','integer'});
assert(o.hals==0 || o.safeguard,'HALS requires the readout safeguard.');
assert(~(o.contract_start && o.balance_start),'Select only one start transformation.');
side=.5; cap=.08;
if isfield(o,'transfer_scale')
    validateattributes(o.transfer_scale,{'numeric'},{'scalar','finite','real','positive'});
    assert(o.balance_gradient,'Transfer requires balanced directions.');
end
joint=isfield(o,'radii');
if joint
    assert(o.balance_gradient,'Relative radii require balanced joint steps.');
    validateattributes(o.radii,{'numeric'},{'real','vector','numel',3,'positive','finite'});
    validateattributes(o.step_cap,{'numeric'},{'real','scalar','positive','finite'});
    validateattributes(o.rec_growth,{'numeric'},{'real','scalar','nonnegative','finite'});
end
if isfield(o,'transport')
    assert(joint && ~o.local_only,'Transport requires joint updates and nonlocal gradients.');
    validateattributes(o.transport,{'numeric'},{'vector','real','finite','numel',4,'nonnegative'});
    assert(o.transport(1)>0 && o.transport(2)<=1 && o.transport(3)>0,'Invalid transport parameters.');
end
if isfield(o,'predict_radius')
    validateattributes(o.predict_radius,{'numeric'},{'real','scalar','finite','>=',0,'<=',1});
    assert(isfield(o,'transport'),'Prediction requires cosine transport.');
end
usePreview=isfield(o,'predict_code');
if usePreview, validateattributes(o.predict_code,{'logical'},{'scalar'}); end
usePreview=usePreview && o.predict_code;
assert(~usePreview || (joint && isfield(o,'transport') && strcmp(o.branch,'both')), ...
    'Code prediction needs joint updates, transport and both branches.');
observed=isfield(o,'observed_preview');
if observed, validateattributes(o.observed_preview,{'logical'},{'scalar'}); end
observed=observed && o.observed_preview;
respond=isfield(o,'response_gain');
if respond
    validateattributes(o.response_gain,{'numeric'},{'real','finite','scalar','nonnegative'});
    respond=o.response_gain>0;
end
if observed || respond
    assert(joint && strcmp(o.branch,'both') && isfield(o,'transport') && ~usePreview && ...
        ~(respond && isfield(o,'groups_per_class')) && ...
        ~(isfield(o,'predict_chains') && o.predict_chains),'Incompatible preview options.');
end
if isfield(o,'predict_chains')
    validateattributes(o.predict_chains,{'logical'},{'scalar'});
    assert(~o.predict_chains || joint,'Prediction requires safeguarded joint steps.');
end
if isfield(o,'tangent_chains')
    validateattributes(o.tangent_chains,{'logical'},{'scalar'});
end
if isfield(o,'reuse_pilot')
    validateattributes(o.reuse_pilot,{'logical'},{'scalar'});
end
if isfield(o,'scale_chains')
    validateattributes(o.scale_chains,{'logical'},{'scalar'});
    assert(~o.scale_chains || joint,'Chain scaling requires joint steps.');
end
if isfield(o,'filter_view') || isfield(o,'filter_gain')
    assert(isfield(o,'filter_view') && isfield(o,'filter_gain') && ...
        any(strcmp(o.filter_view,{'code','residual'})) && isfield(o,'transport') && ...
        strcmp(o.branch,'both'),'Filtering requires both branches and transport.');
    validateattributes(o.filter_gain,{'numeric'},{'scalar','real','finite','nonnegative'});
end
if isfield(o,'recover_step')
    validateattributes(o.recover_step,{'logical'},{'scalar'});
end
if isfield(o,'residual_view') || isfield(o,'residual_logit')
    assert(isfield(o,'residual_view') && isfield(o,'residual_logit') && ...
        isfield(o,'transport') && o.transport(2)==0 && ...
        any(strcmp(o.residual_view,{'error','basis','code'})), ...
        'Expected one residual view and code-only base transport.');
    validateattributes(o.residual_logit,{'numeric'},{'real','scalar','positive','finite'});
end
if isfield(o,'schedule')
    validateattributes(o.schedule,{'numeric'},{'vector','real','finite','positive','numel',o.max_iter});
    assert(joint,'Schedule replay requires joint steps.');
end
if isfield(o,'head_steps')
    validateattributes(o.head_steps,{'numeric'},{'scalar','positive','integer','finite'});
end
validateattributes(K,{'numeric'},{'scalar','integer','positive','<=',n});
if ~isfield(o,'readout_steps'), o.readout_steps=1; end
validateattributes(o.readout_steps,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(o.max_iter,{'numeric'},{'integer','scalar','nonnegative','finite'});
for key={'alpha','tol'}
    validateattributes(o.(key{1}),{'numeric'},{'real','scalar','nonnegative','finite'});
end
for key={'left','right'}
    validateattributes(o.(key{1}),{'numeric'},{'integer','scalar','positive','finite'});
end
validateattributes(o.seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-1});
validateattributes(o.step,{'numeric'},{'real','scalar','positive','finite'});
assert(any(strcmp(o.branch,{'both','shallow','deep'})));
if islogical(idx)
    assert(isvector(idx) && numel(idx)==n,'Invalid mask.');
    idx=find(idx);
end
assert(numel(idx)==numel(labels) && numel(unique(idx))==numel(idx),'Invalid label count or duplicate indices.');
if ~isempty(idx)
    validateattributes(idx,{'numeric'},{'vector','integer','positive','<=',n});
    validateattributes(labels,{'numeric'},{'vector','integer','positive','<=',K});
end
idx=double(idx(:)'); labels=double(labels(:)');
vocabulary=[];
if o.calibrate && ~isempty(idx) && o.alpha>0
    [idx,perm]=sort(idx); labels=labels(perm);
    [labels,vocabulary]=gdnmf_observed(idx,labels,K);
end
if isempty(idx) || o.alpha==0
    idx=[]; o.alpha=0; Y=zeros(0,0,o.precision);
else
    Y=cast(full(sparse(labels,1:numel(idx),1,K,numel(idx))),o.precision);
end
if isempty(idx) && isfield(o,'scale_chains'), o.scale_chains=false; end
if isempty(idx) && isfield(o,'tangent_chains'), o.tangent_chains=false; end
recover=~isempty(idx) && isfield(o,'recover_step') && o.recover_step;
assert(~recover || joint,'Step recovery requires joint steps.');
pool=[];
if isfield(o,'groups_per_class')
    assert(isfield(o,'transport') && o.calibrate,'Grouping requires canonical observed labels.');
    pool=gdnmf_reference_groups(labels,o.groups_per_class);
end
if isempty(a), a=gdnmf_pretrain(X,o); end
assert(isequal(a.size,[p n]) && a.opts.decay_rate==o.decay_rate && ...
    strcmp(a.opts.precision,o.precision) && numel(a.F)>=o.left && numel(a.G)>=o.right, ...
    'Incompatible pretraining cache.');
X=cast(X,o.precision); assert(any(X(:)>0) && all(isfinite(X(:))));
assert(isequal(a.input,X),'Pretraining data or column order changed.');
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(mod(double(o.seed)+100003,2^32),'twister');
M.branch=o.branch; M.H=a.G{o.right};
if o.hals>0, M.hals=o.hals; end
if o.local_only, M.local_only=true; end
if isfield(o,'transfer_scale') && ~isempty(idx)
    M.transfer_scale=o.transfer_scale;
    side=.1; cap=o.step;
end
if o.row_tangent, M.row_tangent=true; end
if isfield(o,'filter_view') && ~isempty(idx)
    M.filter_view=o.filter_view; M.filter_gain=o.filter_gain;
    M.filter_limit=4096;
    if isfield(o,'filter_limit'), M.filter_limit=o.filter_limit; end
end
if isfield(o,'residual_view') && ~isempty(idx)
    M.residual_view=o.residual_view; M.residual_logit=o.residual_logit;
end
if isfield(o,'center_observed')
    validateattributes(o.center_observed,{'logical'},{'scalar'});
    if o.center_observed && numel(unique(labels))>1, M.center_observed=true; end
end
if o.stream_transfer, M.stream_transfer=true; end
if isfield(o,'balance_transport')
    validateattributes(o.balance_transport,{'logical'},{'scalar'});
    if o.balance_transport
        assert(isfield(o,'transport') && o.transport(2)==0 && isfield(o,'residual_view') && ...
            strcmp(o.residual_view,'error') && ~respond && ~isfield(o,'groups_per_class') && ...
            (~isfield(o,'predict_radius') || o.predict_radius==0), ...
            'Balanced transfer requires centered code and residual views without pooling or response logits.');
        M.balance_transport=true;
    end
end
if isfield(o,'predict_radius'), M.predict_radius=o.predict_radius; end
radii=[side side side];
if joint && ~isempty(idx)
    radii=o.radii; cap=o.step_cap;
    assert(o.step<=cap,'Initial step exceeds the configured cap.');
end
if ~isempty(memo)
    M.H=memo.H;
elseif o.contract_start
    M.H=gdnmf_contract_start(X,M.H);
elseif o.balance_start
    % Initialization only. The fitted code is never rescaled for scoring.
    s=sqrt(sum(M.H.^2,1));
    keep=s>0;
    if any(keep)
        M.H(:,keep)=bsxfun(@times,M.H(:,keep),mean(s(keep))./s(keep));
    end
end
initialH=M.H;
M.F=[]; M.S=[]; M.L={}; M.R={}; M.W=[]; M.U=[]; M.V=[];
if ~strcmp(o.branch,'shallow')
    M.F=a.F{o.left}; M.S=a.S;
    M.L=a.L(1:o.left-1); M.R=a.R(1:o.right-1);
end
if o.readout_steps>1, M.readout_steps=o.readout_steps; end
if isfield(o,'head_steps'), M.head_steps=o.head_steps; end
if o.balance_gradient && o.freeze_left, M.fixedF=true; end
if o.balance_gradient && o.freeze_right, M.fixedR=true; end
if o.accurate, M.accurate=true; end
if o.compact, M.compact=true; end
if o.flush_readouts, M.flush_readouts=true; end
if o.safeguard, M.reuse=true; end
start=[];
stream=o.stream_fit;
% Use only on safeguarded, joint HALS trials. The initial and final
% residuals, and every differentiable cache, remain explicit.
trialPart='all';
if stream && o.safeguard && o.hals>0 && o.accurate && ~o.split_steps && strcmp(o.branch,'both')
    trialPart='trial';
end
if o.calibrate
    if ~isempty(memo)
        [M,start]=gdnmf_calibrate(M,X,idx,Y,memo);
    elseif nargout>2 || stream || (isfield(o,'fast_products') && o.fast_products)
        [M,start]=gdnmf_calibrate(M,X,idx,Y);
    else
        M=gdnmf_calibrate(M,X,idx,Y);
    end
else
    % Draw in a fixed order so common readouts match in branch ablations.
    r=size(M.H,1);
    W=rand(p,r,o.precision);
    if ~strcmp(o.branch,'deep'), M.W=W; end
    if ~isempty(idx)
        U=rand(K,size(a.G{1},1),o.precision); V=rand(K,r,o.precision);
        if ~strcmp(o.branch,'shallow'), M.U=U; end
        if ~strcmp(o.branch,'deep'), M.V=V; end
    end
    % Empty readouts must retain their inner dimensions for no-label products.
    if isempty(idx)
        if ~strcmp(o.branch,'shallow'), M.U=zeros(0,size(a.G{1},1),o.precision); end
        if ~strcmp(o.branch,'deep'), M.V=zeros(0,r,o.precision); end
    end
end
[f,~,c]=gdnmf_objective(M,X,idx,Y,o.alpha,start,true);
start=[];
assert(isfinite(f),'Nonfinite initial loss.');
if nargout>2 && isempty(memo)
    % Whitelist only label-independent state. At the initial point,
    % J, B0 and W0 are the same for every mask. Add the supervision
    % term *after* retrieval, at the current set of observed columns.
    init=struct();
    for key={'A','F','G','ZL','ZR','E','reconstruction'}
        init.(key{1})=c.(key{1});
    end
    if o.max_iter>0
        init.J=c.E*c.G{1}';
        init.B0=c.A'*c.E;
        init.W0=M.W'*c.E;
        c.J=init.J; c.B0=init.B0; c.W0=init.W0;
    end
    memo=struct('S',M.S,'W',M.W,'H',M.H,'initial',init);
end
history=zeros(o.max_iter+1,3); steps=zeros(o.max_iter,1);
history(1,:)=[f c.reconstruction c.supervision];
encoder=zeros(o.max_iter,1);
if o.balance_gradient
    diagnostics=zeros(o.max_iter,3);
    if joint, recGain=zeros(o.max_iter,1); end
    transport=isfield(o,'transport') && ~isempty(idx);
    if transport, mixing=zeros(o.max_iter,1); end
    if isempty(idx), o.step=min(o.step,.01); end
end
predict=isfield(o,'predict_chains') && o.predict_chains && ~isempty(idx) && ~isempty(M.F);
predicted=false;
fixedKernel=[];
lookahead=usePreview && ~isempty(idx);
observed=observed && ~isempty(idx);
respond=respond && ~isempty(idx);
if lookahead || observed, previewUsed=false(1,3); end
if respond, M.response_gain=o.response_gain; end
if isfield(o,'stationary')
    validateattributes(o.stationary,{'logical'},{'scalar'});
    if o.stationary && ~isempty(idx)
        assert(isfield(M,'filter_view') && strcmp(M.filter_view,'residual') && ...
            n<=min(M.filter_limit,4096),'Stationary filtering needs all residual references.');
        M.stationary=true;
    end
end
leftCache=[];
% The predictor displaces F,L,S before H. The first line search trial
% can reuse that left product exactly when the radius matches.
reusePilot=predict && strcmp(o.branch,'both') && isfield(o,'reuse_pilot') && o.reuse_pilot;
step=o.step; count=0; reason='budget';
% In split mode first update the transformations with an independent
% line search. Recompute the shared H,S gradient at the accepted state.
chainStep=o.step;
chainLoss=zeros(o.max_iter,1); chainSteps=chainLoss;
canMove=o.split_steps && ~strcmp(o.branch,'shallow') && ...
    (~o.freeze_left || (~o.freeze_right && ~isempty(M.R)));
for t=1:o.max_iter
    base=f; chain=f;
    if isfield(o,'schedule'), step=o.schedule(t); end
    if canMove
        [~,D]=gdnmf_objective(M,X,idx,Y,o.alpha,c,false,false,true,'chains');
        D=chain_direction(M,D,o);
        scale=chainStep;
        for ls=1:16
            T=chain_trial(M,D,scale,o);
            [v,~,trial]=gdnmf_objective(T,X,idx,Y,o.alpha,[],true);
            if isfinite(v) && v<=base
                M=T; c=trial; chain=v;
                chainSteps(t)=scale;
                chainStep=min(.08,scale*1.2);
                break
            end
            trial=[]; scale=scale/2;
        end
        trial=[]; T=[];
    end
    chainLoss(t)=chain;
    part='all';
    if o.split_steps, part='shared'; end
    [~,D,c]=gdnmf_objective(M,X,idx,Y,o.alpha,c,false,false,true,part);
    if observed && t==1
        [D,previewUsed]=gdnmf_observed_preview(M,c,D,X,idx,Y,o);
    end
    preview=lookahead && t==1;
    if preview
        % Move H virtually before differentiating the chains. The first
        % sweep has no feedback multiplier. Keep the probe independent
        % of the accepted radius, including in common-step replays.
        [z0,diag0,fixedKernel,memo]=initial_direction(M,c,D.H,idx,o.transport,pool,memo,nargout>2);
        [D,previewUsed]=preview_chains(M,c,D,z0,X,idx,Y,o);
    end
    if ~strcmp(o.branch,'shallow'), D.S=direction(M.S,D.S); end
    if ~o.split_steps, D=chain_direction(M,D,o); end
    if o.balance_gradient && ~isempty(M.F) && ~isempty(idx)
        % Each factor participates in the same deep product. Keep their
        % individual trust radii smaller than that of the shared code.
        D.S=radii(1)*D.S;
        if ~o.freeze_left
            D.F=radii(2)*D.F;
            for j=1:numel(D.L), D.L{j}=radii(2)*D.L{j}; end
        end
        if ~o.freeze_right
            for j=1:numel(D.R), D.R{j}=radii(3)*D.R{j}; end
        end
    end
    if o.balance_gradient
        if respond && t==1
            views=gdnmf_response(M,c,D,o,idx);
        end
        if respond, c.response=views; end
        policy=[];
        if transport
            % Feedback uses the accepted encoder trial only. No readout
            % improvement or score on an unobserved column enters here.
            rate=0;
            if t>1, rate=max(0,recGain(t-1))/steps(t-1); end
            mixing(t)=o.transport(3)*(1+min(3,o.transport(4)*rate));
            policy=[o.transport(1) o.transport(2) mixing(t)];
        end
        used=false;
        if predict && t==1
            % The pilot uses a fixed initial radius. Scheduled replays and
            % backtracking change only the accepted joint displacement.
            P=chain_trial(M,D,o.step,o);
            P.S=max(0,M.S-o.step*D.S);
            [pilot,dp,cp]=gdnmf_objective(P,X,idx,Y,o.alpha,[],false,false,true,'code');
            if reusePilot && step==o.step
                leftCache=struct('predicted_left',true,'F',{cp.F},'ZL',{cp.ZL},'A',cp.A);
            end
            if isfinite(pilot)
                [z,stats,kernel]=gdnmf_code_direction(P,cp,dp.H,idx,policy,pool,fixedKernel);
                slope=dot(z(:),D.H(:));
                if isfinite(slope) && slope>0
                    D.H=z; diagnostics(t,:)=stats; used=true;
                    fixedKernel=kernel;
                end
            end
            P=[]; dp=[]; cp=[]; z=[];
            predicted=used;
        end
        if ~used && preview
            D.H=z0; diagnostics(t,:)=diag0;
        elseif ~used && t==1 && ~predict && isfield(M,'stationary')
            % The observed preview and response logits do not change c.E.
            [D.H,diagnostics(t,:),fixedKernel,memo]=initial_direction(M,c,D.H,idx,policy,pool,memo,nargout>2);
        elseif ~used
            [D.H,diagnostics(t,:),fixedKernel]=gdnmf_code_direction(M,c,D.H,idx,policy,pool,fixedKernel);
        end
    end
    D.H=direction(M.H,D.H);
    % Retain only G1 on a possible full rollback. Split mode needs
    % the accepted chain cache if the shared trial alone is rejected.
    if o.compact
        if chainSteps(t)==0, c=struct('G',{{c.G{1}}}); end
        after=[]; next=[]; N=[];
    end
    accepted=false;
    for ls=1:24
        T=M; T.H=max(0,M.H-step*D.H);
        if ~strcmp(o.branch,'shallow'), T.S=max(0,M.S-step*D.S); end
        if ~o.split_steps, T=chain_trial(T,D,step,o); end
        [g,~,next,T]=gdnmf_objective(T,X,idx,Y,o.alpha,leftCache,true,~o.safeguard,false,trialPart);
        leftCache=[]; % invalid for any retry or later sweep
        if isfield(next,'margin') && abs(g-chain)<=next.margin
            % Resolve close comparisons by forming the actual residual.
            [g,~,next]=gdnmf_objective(T,X,idx,Y,o.alpha,next,true,false,false,'resolve');
        end
        if isfinite(g) && g<=chain, accepted=true; break; end
        if o.compact, next=[]; end
        % A coarse halving can discard a feasible long step. Try four
        % closer fractions first, then return to geometric halving.
        if recover && ls<=4, step=.8*step; else, step=step/2; end
    end
    if ~accepted
        if chainSteps(t)==0, reason='line_search'; break; end
        T=M; next=c; g=chain;
    else
        steps(t)=step;
    end
    encoder(t)=g;
    if joint
        % Measure the joint trial BEFORE refitting any decoder. A decrease
        % can support a larger next proposal. It never bypasses backtracking.
        recGain(t)=(history(t,2)-next.reconstruction)/max(history(t,2),eps);
    end
    if o.safeguard
        [q,~,after,N]=gdnmf_objective(T,X,idx,Y,o.alpha,next,true,true);
        if isfield(next,'margin') && (~isfinite(q) || q>=g-next.margin)
            % A rejected readout needs the original encoder gradient cache.
            [g,~,next]=gdnmf_objective(T,X,idx,Y,o.alpha,next,true,false,false,'resolve');
            encoder(t)=g;
            if joint, recGain(t)=(history(t,2)-next.reconstruction)/max(history(t,2),eps); end
        end
        if isfinite(q) && q<=g, T=N; g=q; next=after; end
    end
    rel=(base-g)/max(base,eps); M=T; c=next; f=g;
    count=t; history(t+1,:)=[f c.reconstruction c.supervision];
    if rel<o.tol, reason='tolerance'; break; end
    if joint && ~isempty(idx)
        step=min(cap,step*(1+o.rec_growth*max(0,recGain(t))));
        % Recover ONLY the next proposal. Replay still overwrites the
        % proposal above and every accepted step must pass the same loss test.
        if recover, step=max(o.step,step); end
    else
        step=min(cap,step*1.2);
    end
end
H=M.H;
if nargout>1
    if ~isempty(vocabulary)
        if ~isempty(M.U), M.U(vocabulary,:)=M.U; end
        if ~isempty(M.V), M.V(vocabulary,:)=M.V; end
    end
    m=struct('params',M,'history',history(1:count+1,:),'steps',steps(1:count), ...
        'stop',reason,'idx',idx,'G1',c.G{1},'init',initialH,'opts',o, ...
        'pretraining',a.opts,'warm',a.warm);
    if isfield(o,'predict_chains'), m.predicted=predicted && count>0; end
    if lookahead || observed, m.preview_blocks=previewUsed; end
    if o.balance_gradient && transport
        m.mixing=mixing(1:count);
        m.references=numel(idx);
        if ~isempty(pool), m.references=numel(pool.counts); end
    end
    if joint, m.encoder_rec_gain=recGain(1:count); end
    if o.balance_gradient, m.gradient_stats=diagnostics(1:count,:); end
    if o.split_steps
        m.chain_loss=chainLoss(1:count); m.chain_steps=chainSteps(1:count);
    end
    if o.safeguard, m.encoder_loss=encoder(1:count); end
end
end

function [z,stats,kernel,memo]=initial_direction(M,c,g,idx,policy,pool,memo,saveRaw)
% Only the initial reconstruction residual is label-independent. Reuse
% its unnormalized weights so the first product retains its rounding.
% Never cache a chain pilot, response logits or a transported derivative.
if isfield(memo,'initialKernel')
    [z,stats,kernel]=gdnmf_code_direction(M,c,g,idx,policy,pool,[],memo.initialKernel);
elseif saveRaw && isfield(M,'stationary')
    [z,stats,kernel,raw]=gdnmf_code_direction(M,c,g,idx,policy,pool);
    if ~isempty(raw), memo.initialKernel=raw; end
else
    [z,stats,kernel]=gdnmf_code_direction(M,c,g,idx,policy,pool);
end
end

function [D,used]=preview_chains(M,c,D,z,X,idx,Y,o)
% One supervised H probe gives F,L a label-dependent residual before
% the first accepted update. Nothing from this probe is scored or
% committed. Backtracking always starts at M on the original objective.
used=false(1,3);
P=M; P.H=max(0,M.H-o.step*direction(M.H,z));
left=struct('predicted_left',true,'F',{c.F},'ZL',{c.ZL},'A',c.A);
[value,~,u]=gdnmf_objective(P,X,idx,Y,o.alpha,left,true);
if ~isfinite(value), return; end
% Reuse the left chain and compute the cross product only once.
u.J=u.E*u.G{1}';
probeS=u.F{1}'*u.J;
if aligned(probeS,D.S), D.S=probeS; used(1)=true; end
if o.freeze_left && (o.freeze_right || isempty(M.R)), return; end
[~,Q]=gdnmf_objective(P,X,idx,Y,o.alpha,u,false,false,true,'chains');
if ~o.freeze_left && aligned(Q.F,D.F) && compatible(Q.L,D.L)
    D.F=Q.F; D.L=Q.L; used(2)=true;
end
if ~o.freeze_right && ~isempty(M.R) && compatible(Q.R,D.R)
    D.R=Q.R; used(3)=true;
end
end

function ok=compatible(a,b)
ok=true;
for j=1:numel(a)
    if ~aligned(a{j},b{j}), ok=false; return; end
end
end

function ok=aligned(a,b)
s=dot(a(:),b(:)); ok=isfinite(s) && s>0;
end

function D=chain_direction(M,D,o)
% Diagonal of the input Gram of each inner linear map. A ridge equal
% to the mean diagonal controls inactive channels. Normalize the relative
% radius after applying the positive scaling. Never change frozen blocks.
if isfield(o,'scale_chains') && o.scale_chains
    if ~o.freeze_left && ~isempty(M.L)
        j=numel(M.L);
        D.F=balance(D.F,sum(M.L{j}.^2,2)');
        D.L{j}=balance(D.L{j},sum(M.F.^2,1)');
    end
    if ~o.freeze_right && ~isempty(M.R)
        j=numel(M.R);
        D.R{j}=balance(D.R{j},sum(M.H.^2,2)');
    end
end
tangent=isfield(o,'tangent_chains') && o.tangent_chains;
if ~o.freeze_left && ~isempty(M.F)
    D.F=transform_direction(M.F,D.F,tangent,1);
    for j=1:numel(M.L), D.L{j}=transform_direction(M.L{j},D.L{j},tangent,1); end
end
if ~o.freeze_right
    for j=1:numel(M.R), D.R{j}=transform_direction(M.R{j},D.R{j},tangent,2); end
end
end

function g=balance(g,power)
s=mean(power);
if s>0 && isfinite(s) && all(isfinite(power(:)))
    g=bsxfun(@rdivide,g,1+power/s);
end
end

function g=transform_direction(x,g,tangent,axis)
% Suppress rescaling of individual basis columns and feature rows.
% At a zero coordinate the radial term vanishes. Project active entries
% first, then remove the radial component before radius normalization.
if tangent
    g(x==0 & g>0)=0;
    energy=sum(x.*x,axis);
    radial=sum(x.*g,axis)./max(energy,realmin(class(x)));
    z=g-bsxfun(@times,x,radial);
    % Avoid magnifying roundoff on nearly radial or degenerate blocks.
    if norm(z,'fro')>sqrt(eps(class(x)))*norm(g,'fro') && dot(z(:),g(:))>0
        g=z;
    end
end
g=direction(x,g);
end

function T=chain_trial(T,D,step,o)
if ~o.freeze_left && ~isempty(T.F)
    T.F=max(0,T.F-step*D.F);
    for j=1:numel(T.L), T.L{j}=max(0,T.L{j}-step*D.L{j}); end
end
if ~o.freeze_right
    for j=1:numel(T.R), T.R{j}=max(0,T.R{j}-step*D.R{j}); end
end
end

function g=direction(x,g)
% Projected descent with a separate positive scale for each parameter.
g(x==0 & g>0)=0;
g=g*(norm(x,'fro')/max(norm(g,'fro'),1e-20));
end
