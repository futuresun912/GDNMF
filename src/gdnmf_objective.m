function [loss,d,cache,M] = gdnmf_objective(M,X,idx,Y,alpha,cache,forwardOnly,updateMU,encoderOnly,part)
%GDNMF_OBJECTIVE Equation (10), and its derivative at one common iterate.
% X is p by n. Y contains ONLY the labeled columns, in idx order.
% Optional cache must correspond to exactly this model and batch.
% Optional updateMU performs (24)-(26) or HALS for W after rebuilding the chains.
% Request the fourth output in that case. It is the state scored below.
% With an accepted trial cache, MU reuses its unchanged hidden factors.
% encoderOnly skips unused W,U,V gradients in a projected encoder sweep.
% The split solver requests only chain or shared (H,S) derivatives.
% Unrequested blocks must not be used by the caller.
% 'trial' defers the full residual of joint HALS proposals. The returned
% compact cache is only for an immediately subsequent readout update or
% 'resolve' call. Never differentiate an unresolved trial.
if nargin<10, part='all'; end
if nargin<9, encoderOnly=false; end
% A transform-first prediction needs only the H derivative. Avoid
% E*G' and all gradients of F, L, S and R for that temporary state.
codeOnly=strcmp(part,'code');
chains=~strcmp(part,'shared') && ~codeOnly; shared=~strcmp(part,'chains');
if nargin<8, updateMU=false; end
if updateMU, assert(nargout==4,'MU requires updated parameters.'); end
if nargin<6 || isempty(cache)
    trial=strcmp(part,'trial');
    if trial
        assert(forwardOnly && ~updateMU && M.reuse && M.accurate && ...
               M.hals>0 && strcmp(M.branch,'both'),'Invalid HALS trial.');
    end
    [cache,M]=forward(M,X,idx,Y,alpha,updateMU,trial);
elseif isfield(cache,'predicted_left')
    % The first joint trial has exactly the predictor's F,L,S. Its H
    % differs, so rebuild all right activations and both residuals.
    assert(forwardOnly && ~updateMU && strcmp(M.branch,'both'));
    cache=right_chain(M,rmfield(cache,'predicted_left'));
    cache=residuals(M,cache,X,idx,Y,alpha,strcmp(part,'trial'));
elseif isfield(cache,'refresh_labels')
    assert(forwardOnly && ~updateMU && strcmp(M.branch,'both') && M.accurate);
    cache=rmfield(cache,'refresh_labels');
    residual=M.U*cache.G{1}(:,idx)-Y;
    residual=residual+M.V*M.H(:,idx);
    cache.supervision=.5*double(alpha)*squared(residual,isfield(M,'compact') && M.compact);
    cache.loss=cache.reconstruction+cache.supervision;
    cache.B=alpha*residual;
elseif isfield(cache,'calibrated')
    assert(~updateMU);
    cache=residuals(M,rmfield(cache,'calibrated'),X,idx,Y,alpha);
elseif strcmp(part,'resolve')
    assert(~updateMU && isfield(cache,'margin'));
    cache=residuals(M,rmfield(cache,'margin'),X,idx,Y,alpha);
elseif updateMU
    % Reuse only the nonlinear chains of the accepted trial.
    M=multiply(M,cache,X,idx,Y,alpha);
    if isfield(cache,'gram'), cache=rmfield(cache,{'gram','cross'}); end
    if isfield(cache,'margin'), cache=rmfield(cache,'margin'); end
    cache=residuals(M,cache,X,idx,Y,alpha);
end
loss=cache.loss;
if nargout<2 || (nargin>=7 && forwardOnly), d=[]; return; end
assert(~isempty(cache.E),'Resolve the trial before differentiation.');
d = M;
E=cache.E; B=cache.B;
F=cache.F; G=cache.G;
if ~strcmp(M.branch,'shallow')
    if ~codeOnly
        if isfield(cache,'J'), J=cache.J; else, J=E*G{1}'; end
        if shared, d.S=F{1}'*J; end
    end
    if chains && ~(encoderOnly && isfield(M,'fixedF'))
        a=J*M.S';
        for l=1:numel(M.L)
            z=a.*(2*cache.ZL{l});
            d.L{l}=F{l+1}'*z;
            a=z*M.L{l}';
        end
        d.F=a;
    end
    if ~shared && isempty(M.R), return; end
    if isfield(cache,'B0'), b=cache.B0; else, b=cache.A'*E; end
    % Retain the reconstruction derivative w.r.t. G1 before adding
    % supervision. This product is already required by backpropagation.
    if encoderOnly && ((isfield(M,'residual_view') && strcmp(M.residual_view,'basis')) || ...
            (isfield(M,'response_gain') && ~isfield(M,'fixedR')))
        cache.basis_error=b;
    end
    if ~isempty(idx)
        if encoderOnly, d.U=[]; else, d.U=B*G{1}(:,idx)'; end
        b(:,idx)=b(:,idx)+M.U'*B;
    end
    for l=1:numel(M.R)
        z=b.*(2*cache.ZR{l});
        if chains && ~(encoderOnly && isfield(M,'fixedR')), d.R{l}=z*G{l+1}'; end
        if ~shared && l==numel(M.R), return; end
        b=M.R{l}'*z;
    end
else
    b=zeros(size(M.H),class(X));
end
if ~strcmp(M.branch,'deep')
    if encoderOnly, d.W=[]; else, d.W=E*M.H'; end
    if isfield(cache,'W0'), b=b+cache.W0; else, b=b+M.W'*E; end
    if ~isempty(idx)
        if encoderOnly, d.V=[]; else, d.V=B*M.H(:,idx)'; end
        b(:,idx)=b(:,idx)+M.V'*B;
    end
end
d.H=b;
end

function [c,M]=forward(M,X,idx,Y,alpha,updateMU,trial)
% Rebuild the two nonlinear chains. No stale first-layer variables.
nl=numel(M.L);
c.F=cell(1,nl+1);
c.ZL=cell(1,nl);
c.F{end}=M.F;
for i=nl:-1:1
    c.ZL{i}=c.F{i+1}*M.L{i};
    c.F{i}=c.ZL{i}.^2;
end
c=right_chain(M,c);
if ~strcmp(M.branch,'shallow'), c.A=c.F{1}*M.S; end
if updateMU, M=multiply(M,c,X,idx,Y,alpha); end
c=residuals(M,c,X,idx,Y,alpha,trial);
end

function c=right_chain(M,c)
nr=numel(M.R);
c.G=cell(1,nr+1); c.ZR=cell(1,nr);
c.G{end}=M.H;
for i=nr:-1:1
    c.ZR{i}=M.R{i}*c.G{i+1};
    c.G{i}=c.ZR{i}.^2;
end
end

function c=residuals(M,c,X,idx,Y,alpha,trial)
if nargin<7, trial=false; end
if strcmp(M.branch,'shallow')
    c.E=M.W*M.H-X;
    c.B=M.V*M.H(:,idx)-Y;
else
    if isfield(c,'base')
        c.E=c.base;
        c=rmfield(c,'base');
    else
        c.E=c.A*c.G{1}-X;
        if isfield(M,'reuse') && M.reuse, c.base=c.E; end
    end
    c.B=M.U*c.G{1}(:,idx)-Y;
    if ~strcmp(M.branch,'deep')
        if trial
            c.E=[];
        else
            c.E=c.E+M.W*M.H;
        end
        c.B=c.B+M.V*M.H(:,idx);
    end
end
if isfield(M,'accurate') && M.accurate
    compact=isfield(M,'compact') && M.compact;
    if trial
        % For D = A*G-X, compute ||D+W*H||^2 without forming W*H.
        % HALS reuses both products after the proposal passes descent.
        c.gram=M.H*M.H'; c.cross=-(c.base*M.H');
        baseNorm=squared(c.base,compact);
        t=M.W*c.gram-2*c.cross;
        value=baseNorm+dot(double(M.W(:)),double(t(:)));
        % Resolve ill-conditioned differences and close descent decisions.
        margin=64*double(eps(class(X)))*max(1,size(M.H,1))*max(baseNorm,abs(value));
        if ~isfinite(value) || value<=margin
            c.E=c.base+M.W*M.H;
            c.reconstruction=.5*squared(c.E,compact);
        else
            c.margin=margin;
            c.reconstruction=.5*value;
        end
    else
        c.reconstruction=.5*squared(c.E,compact);
    end
    c.supervision=.5*double(alpha)*squared(c.B,compact);
else
    c.reconstruction=.5*double(norm(c.E,'fro'))^2;
    c.supervision=.5*double(alpha)*double(norm(c.B,'fro'))^2;
end
c.loss=c.reconstruction+c.supervision;
c.B=alpha*c.B;
end

function M=multiply(M,c,X,idx,Y,alpha)
% Compact Q Q' products via observed columns, with fresh U for the V step.
% W denominator is evaluated through narrow Gram products.
deep=~strcmp(M.branch,'shallow'); linear=~strcmp(M.branch,'deep');
H=M.H; G=c.G{1}; tiny=cast(eps,class(X));
% Optional local underflow treatment. No changes to global FP settings.
flush=isfield(M,'flush_readouts') && M.flush_readouts;
floorValue=realmin(class(X));
iters=1;
if isfield(M,'readout_steps'), iters=M.readout_steps; end
if linear && isfield(M,'hals') && M.hals>0
    % Cyclic exact coordinate minimization for W with H and the deep
    % product fixed. Reuse AG-X of the accepted trial when available.
    if isfield(c,'gram')
        cross=c.cross; gram=c.gram;
    else
        gram=H*H';
        if ~deep
            cross=X*H';
        elseif isfield(c,'base')
            cross=-(c.base*H');
        else
            cross=X*H'-c.A*(G*H');
        end
    end
    W=M.W;
    for t=1:M.hals
        for k=1:size(H,1)
            if gram(k,k)>0
                W(:,k)=max(0,W(:,k)+(cross(:,k)-W*gram(:,k))/gram(k,k));
            end
        end
    end
    M.W=W;
elseif linear
    num=X*H'; gram=H*H';
    if deep, fixed=c.A*(G*H'); end
    for t=1:iters
        D=M.W*gram;
        if deep, D=D+fixed; end
        M.W=M.W.*(num./(D+tiny));
        if flush, M.W(M.W<floorValue)=0; end
    end
end
if isempty(idx) || alpha==0, return; end
H=H(:,idx); G=G(:,idx);
if deep, numU=Y*G'; end
if linear, numV=Y*H'; end
% More label-only sweeps can be done without another product with X.
if isfield(M,'head_steps'), iters=M.head_steps; end
% Cache each unchanged half-prediction across the U and V updates.
% The fresh U still enters the V update within the same sweep.
if deep && linear, predU=M.U*G; end
for t=1:iters
    if deep
        if linear
            predV=M.V*H;
            pred=predU+predV;
        else
            pred=M.U*G;
        end
        M.U=M.U.*(numU./(pred*G'+tiny));
        if flush, M.U(M.U<floorValue)=0; end
    end
    if linear
        if deep
            predU=M.U*G;
            pred=predV+predU;
        else
            pred=M.V*H;
        end
        M.V=M.V.*(numV./(pred*H'+tiny));
        if flush, M.V(M.V<floorValue)=0; end
    end
end
end

function v=squared(A,compact)
if isempty(A), v=0; return; end
% Cost of converting all residuals at once can be dominated by memory
% traffic. Bound the temporary double vector to 512 KiB for large singles.
if ~compact || ~isa(A,'single') || numel(A)<=65536
    x=double(A(:)); v=dot(x,x);
else
    v=0;
    for first=1:65536:numel(A)
        x=double(A(first:min(first+65535,end)));
        v=v+dot(x,x);
    end
end
end
