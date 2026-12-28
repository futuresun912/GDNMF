function [H,m]=gdnmf_paper(X,idx,labels,K,o,a)
%GDNMF_PAPER Two-stage GDNMF and GD^2NMF (IJCAI 2023, Eqs. 7 and 10).
%   X is p by n. Supply only the q labels at idx. Without labels use [],[].
%   o=gdnmf_paper_config(). An optional, label-free gdnmf_pretrain cache
%   must be computed on exactly X, in the same order and precision.
%   gdnmf_v6_config enables deterministic readouts and two descent checks.
%   Shorter prefixes of the two chains support paired ablations.
if nargin<5, o=gdnmf_paper_config(); end
validateattributes(X,{'numeric'},{'2d','nonempty','real','finite','nonnegative','nonsparse'});
[p,n]=size(X);
for key={'calibrate','safeguard','accurate','flush_readouts','compact','freeze_left','freeze_right'}
    if ~isfield(o,key{1}), o.(key{1})=false; end
    validateattributes(o.(key{1}),{'logical'},{'scalar'});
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
if nargin<6, a=gdnmf_pretrain(X,o); end
assert(isequal(a.size,[p n]) && a.opts.decay_rate==o.decay_rate && ...
    strcmp(a.opts.precision,o.precision) && numel(a.F)>=o.left && numel(a.G)>=o.right, ...
    'Incompatible pretraining cache.');
X=cast(X,o.precision); assert(any(X(:)>0) && all(isfinite(X(:))));
assert(isequal(a.input,X),'Pretraining data or column order changed.');
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(mod(double(o.seed)+100003,2^32),'twister');
M.branch=o.branch; M.H=a.G{o.right};
M.F=[]; M.S=[]; M.L={}; M.R={}; M.W=[]; M.U=[]; M.V=[];
if ~strcmp(o.branch,'shallow')
    M.F=a.F{o.left}; M.S=a.S;
    M.L=a.L(1:o.left-1); M.R=a.R(1:o.right-1);
end
if o.readout_steps>1, M.readout_steps=o.readout_steps; end
if o.accurate, M.accurate=true; end
if o.compact, M.compact=true; end
if o.flush_readouts, M.flush_readouts=true; end
if o.safeguard, M.reuse=true; end
if o.calibrate
    M=gdnmf_calibrate(M,X,idx,Y);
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
[f,~,c]=gdnmf_objective(M,X,idx,Y,o.alpha,[],true);
assert(isfinite(f),'Nonfinite initial loss.');
history=zeros(o.max_iter+1,3); steps=zeros(o.max_iter,1);
history(1,:)=[f c.reconstruction c.supervision];
encoder=zeros(o.max_iter,1);
step=o.step; count=0; reason='budget';
for t=1:o.max_iter
    [~,D]=gdnmf_objective(M,X,idx,Y,o.alpha,c,false,false,true);
    % All backpropagated derivatives use a single common model state.
    D.H=direction(M.H,D.H);
    if ~strcmp(o.branch,'shallow')
        D.F=direction(M.F,D.F); D.S=direction(M.S,D.S);
    end
    for j=1:numel(M.L), D.L{j}=direction(M.L{j},D.L{j}); end
    for j=1:numel(M.R), D.R{j}=direction(M.R{j},D.R{j}); end
    % Only G1 is needed from the old cache if every trial is rejected.
    % Drop all dense residual references before allocating the next trial.
    if o.compact
        c=struct('G',{{c.G{1}}});
        after=[]; next=[]; N=[];
    end
    accepted=false;
    for ls=1:24
        T=M; T.H=max(0,M.H-step*D.H);
        if ~strcmp(o.branch,'shallow')
            if ~o.freeze_left, T.F=max(0,M.F-step*D.F); end
            T.S=max(0,M.S-step*D.S);
        end
        if ~o.freeze_left
            for j=1:numel(M.L), T.L{j}=max(0,M.L{j}-step*D.L{j}); end
        end
        if ~o.freeze_right
            for j=1:numel(M.R), T.R{j}=max(0,M.R{j}-step*D.R{j}); end
        end
        [g,~,next,T]=gdnmf_objective(T,X,idx,Y,o.alpha,[],true,~o.safeguard);
        if isfinite(g) && g<=f, accepted=true; break; end
        if o.compact, next=[]; end
        step=step/2;
    end
    if ~accepted, reason='line_search'; break; end
    encoder(t)=g;
    if o.safeguard
        % Only update the readouts after the encoder passed on its own.
        [q,~,after,N]=gdnmf_objective(T,X,idx,Y,o.alpha,next,true,true);
        if isfinite(q) && q<=g, T=N; g=q; next=after; end
    end
    rel=(f-g)/max(f,eps); M=T; c=next; f=g;
    count=t; history(t+1,:)=[f c.reconstruction c.supervision]; steps(t)=step;
    if rel<o.tol, reason='tolerance'; break; end
    step=min(.08,step*1.2);
end
H=M.H;
if nargout>1
    if ~isempty(vocabulary)
        if ~isempty(M.U), M.U(vocabulary,:)=M.U; end
        if ~isempty(M.V), M.V(vocabulary,:)=M.V; end
    end
    m=struct('params',M,'history',history(1:count+1,:),'steps',steps(1:count), ...
        'stop',reason,'idx',idx,'G1',c.G{1},'init',a.G{o.right},'opts',o, ...
        'pretraining',a.opts,'warm',a.warm);
    if o.safeguard, m.encoder_loss=encoder(1:count); end
end
end

function g=direction(x,g)
% Projected descent with a separate positive scale for each parameter.
g(x==0 & g>0)=0;
g=g*(norm(x,'fro')/max(norm(g,'fro'),1e-20));
end
