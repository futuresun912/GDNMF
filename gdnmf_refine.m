function [H,m]=gdnmf_refine(X,H0,idx,labels,K,o)
%GDNMF_REFINE Fit Eq. (10) from a supplied nonnegative embedding.
% H0 and X have samples in columns. Only labels(idx) in idx order are needed.
% All variants initialize the decoder conditionally on the same H0.
validateattributes(X,{'numeric'},{'real','finite','nonempty','nonnegative','2d','nonsparse'});
validateattributes(H0,{'numeric'},{'real','finite','nonnegative','nonempty','2d','nonsparse'});
assert(size(H0,2)==size(X,2) && any(H0(:)),'Invalid starting matrix.');
assert(any(strcmp(o.precision,{'single','double'})) && any(strcmp(o.branch,{'both','shallow','deep'})));
validateattributes(K,{'numeric'},{'integer','positive','scalar','<=',size(X,2)});
assert(numel(idx)==numel(labels) && numel(unique(idx))==numel(idx));
if ~isempty(idx)
    validateattributes(idx,{'numeric'},{'integer','positive','vector','<=',size(X,2)});
    validateattributes(labels,{'numeric'},{'integer','positive','vector','<=',K});
end
for k={'alpha','tol','rate'}, validateattributes(o.(k{1}),{'numeric'},{'scalar','nonnegative','real','finite'}); end
for k={'left','right','width','pre_iter'}, validateattributes(o.(k{1}),{'numeric'},{'scalar','integer','positive','finite'}); end
validateattributes(o.max_iter,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(o.step,{'numeric'},{'scalar','positive','finite','real'});
if ~isfield(o,'head_steps'), o.head_steps=0; end
validateattributes(o.head_steps,{'numeric'},{'scalar','nonnegative','integer','finite'});
old=rng; restore=onCleanup(@()rng(old)); %#ok<NASGU>
rng(o.seed,'twister'); X=cast(X,o.precision); H0=cast(H0,o.precision);
assert(all(isfinite(X(:))) && any(X(:)>0) && all(isfinite(H0(:))) && any(H0(:)>0), ...
    'Expected finite, nonzero data and initialization at the chosen precision.');
if o.alpha==0, idx=[]; labels=[]; end
canonical=isfield(o,'separate') && o.separate && ~isempty(idx);
if canonical, [labels,vocabulary]=gdnmf_observed(idx,labels,K); end
if isempty(idx)
    Y=zeros(0,0,o.precision); o.alpha=0;
else
    Y=cast(full(sparse(double(labels(:)),(1:numel(idx))',1,K,numel(idx))),o.precision);
end
if o.tie && ~isempty(idx)
    group=bsxfun(@rdivide,Y',max(sum(Y,2)',1));
    H0(:,idx)=(H0(:,idx)*group)*Y;
end
M=decoder(X,H0,idx,Y,o);
[f,~,c]=gdnmf_objective(M,X,idx,Y,o.alpha,[],true);
assert(isfinite(f),'Nonfinite objective at initialization.');
history=zeros(o.max_iter+1,3); history(1,:)=[f c.reconstruction c.supervision];
count=0; reason='budget'; step=o.step;
for it=1:o.max_iter
    [~,D]=gdnmf_objective(M,X,idx,Y,o.alpha,c);
    if o.tie && ~isempty(idx), D.H(:,idx)=(D.H(:,idx)*group)*Y; end
    if o.head_steps>0
        % Fit both label heads jointly after the projected update.
        D.U(:)=0; D.V(:)=0;
    end
    D=normalize_blocks(M,D,o);
    ok=false;
    for ls=1:22
        T=advance(M,D,step);
        [val,~,next]=gdnmf_objective(T,X,idx,Y,o.alpha,[],true);
        if isfinite(val) && val<=f, ok=true; break; end
        step=.5*step;
    end
    if ~ok, reason='line_search'; break; end
    if o.head_steps>0 && ~isempty(idx)
        [T,next]=heads(T,next,idx,Y,o);
        val=next.loss;
    end
    rel=(f-val)/max(f,eps);
    M=T; c=next; f=val; count=it;
    history(it+1,:)=[f c.reconstruction c.supervision];
    if rel<o.tol, reason='tolerance'; break; end
    step=min(.08,step*1.2);
end
H=M.H;
if nargout>1
    if canonical
        % Expose the fitted heads in the caller's original label order.
        if ~isempty(M.U), M.U(vocabulary,:)=M.U; end
        if ~isempty(M.V), M.V(vocabulary,:)=M.V; end
    end
    m=struct('params',M,'history',history(1:count+1,:),'stop',reason, ...
        'idx',idx,'G1',c.G{1},'init',H0,'opts',o);
end
end

function M=decoder(X,H,idx,Y,o)
r=size(H,1); b=o.width*r; prec=class(X);
M=struct('branch',o.branch,'S',[],'F',[],'H',H,'W',[],'U',[],'V',[]);
M.L={}; M.R={};
frac=1-.5*strcmp(o.branch,'both');
if ~strcmp(o.branch,'shallow')
    G=H;
    for j=o.right:-1:2
        % Nonnegative expansion with a direct and a mixed part.
        R=eye(size(G,1),prec);
        if j==o.right
            mix=rand(b-r,r,prec).^4;
            R=[R; bsxfun(@rdivide,mix,max(sqrt(sum(mix.^2,2)),1e-15))];
        end
        pre=R*G;
        R=bsxfun(@rdivide,R,max(max(pre,[],2),1e-6));
        M.R{j-1}=R; G=(R*G).^2;
    end
    A=positive_fit(X,G,o.pre_iter);
    M.S=frac*eye(size(A,2),prec);
    M.F=A;
    for j=2:o.left
        Z=sqrt(M.F);
        len=size(Z,2);
        if isfield(o,'exact_left') && o.exact_left && len==r
            % sqrt(F)*I gives an exact lift through the square activation.
            % The extra left factors remain trainable after initialization.
            M.F=Z; M.L{j-1}=eye(r,prec);
            continue
        end
        J=randperm(len,min(len,r));
        F=Z(:,J)+cast(1e-6,prec);
        L=positive_fit(Z',F',1)';
        for i=1:o.pre_iter
            F=F.*((Z*L')./max(F*(L*L'),1e-18));
            L=L.*((F'*Z)./max((F'*F)*L,1e-18));
        end
        M.F=F; M.L{j-1}=L;
    end
    M.U=frac*positive_fit(Y,G(:,idx),o.pre_iter);
end
if ~strcmp(o.branch,'deep')
    M.W=frac*positive_fit(X,H,o.pre_iter);
    M.V=frac*positive_fit(Y,H(:,idx),o.pre_iter);
end
end

function W=positive_fit(A,H,iters)
C=A*H'; B=H*H';
W=bsxfun(@rdivide,C,max(sum(B,1),1e-18));
for i=2:iters, W=W.*(C./max(W*B,1e-18)); end
end

function D=normalize_blocks(M,D,o)
for key={'H','S','F','U','V','W'}
    k=key{1}; if ~isempty(M.(k)), D.(k)=direction(M.(k),D.(k)); end
end
D.H=o.rate*D.H;
for i=1:numel(M.L), D.L{i}=direction(M.L{i},D.L{i}); end
for i=1:numel(M.R), D.R{i}=direction(M.R{i},D.R{i}); end
end
function p=direction(x,g)
g(x==0 & g>0)=0;
p=g*(norm(x,'fro')/max(norm(g,'fro'),1e-18));
end
function T=advance(M,D,s)
T=M;
for key={'H','S','F','U','V','W'}
    k=key{1}; if ~isempty(M.(k)), T.(k)=max(0,M.(k)-s*D.(k)); end
end
for j=1:numel(M.L), T.L{j}=max(0,M.L{j}-s*D.L{j}); end
for j=1:numel(M.R), T.R{j}=max(0,M.R{j}-s*D.R{j}); end
end

function [M,c]=heads(M,c,idx,Y,o)
% With H and G fixed the two heads form a single nonnegative LS problem.
% Evaluate products in sample space, without a square matrix of latent size.
deep=~strcmp(M.branch,'shallow'); linear=~strcmp(M.branch,'deep');
if deep, G=c.G{1}(:,idx); end
if linear, H=M.H(:,idx); end
if deep && linear, Z=[G;H]; A=[M.U M.V];
elseif deep, Z=G; A=M.U;
else, Z=H; A=M.V;
end
N=Y*Z'; pred=A*Z;
for i=1:o.head_steps
    A=A.*(N./max(pred*Z',1e-18));
    pred=A*Z;
    if deep && linear
        U=A(:,1:size(G,1)); V=A(:,size(G,1)+1:end);
        % Use the same evaluation order as gdnmf_objective.
        B=U*G-Y+V*H;
    else
        B=pred-Y;
    end
    sup=.5*double(o.alpha)*double(norm(B,'fro'))^2;
    if ~isfinite(sup) || sup>=c.supervision, break; end
    if deep && linear, M.U=U; M.V=V;
    elseif deep, M.U=A;
    else, M.V=A;
    end
    c.supervision=sup; c.B=o.alpha*B; c.loss=c.reconstruction+sup;
end
end
