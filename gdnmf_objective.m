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
if nargin<10, part='all'; end
if nargin<9, encoderOnly=false; end
chains=~strcmp(part,'shared'); shared=~strcmp(part,'chains');
if nargin<8, updateMU=false; end
if updateMU, assert(nargout==4,'MU requires updated parameters.'); end
if nargin<6 || isempty(cache)
    [cache,M]=forward(M,X,idx,Y,alpha,updateMU);
elseif isfield(cache,'calibrated')
    assert(~updateMU);
    cache=residuals(M,rmfield(cache,'calibrated'),X,idx,Y,alpha);
elseif updateMU
    % Reuse only the nonlinear chains of the accepted trial.
    M=multiply(M,cache,X,idx,Y,alpha);
    cache=residuals(M,cache,X,idx,Y,alpha);
end
loss=cache.loss;
if nargout<2 || (nargin>=7 && forwardOnly), d=[]; return; end
d = M;
E=cache.E; B=cache.B;
F=cache.F; G=cache.G;
if ~strcmp(M.branch,'shallow')
    J=E*G{1}';
    if shared, d.S=F{1}'*J; end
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
    b=cache.A'*E;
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
    b=b+M.W'*E;
    if ~isempty(idx)
        if encoderOnly, d.V=[]; else, d.V=B*M.H(:,idx)'; end
        b(:,idx)=b(:,idx)+M.V'*B;
    end
end
d.H=b;
end

function [c,M]=forward(M,X,idx,Y,alpha,updateMU)
% Rebuild the two nonlinear chains. No stale first-layer variables.
nl=numel(M.L); nr=numel(M.R);
c.F=cell(1,nl+1); c.G=cell(1,nr+1);
c.ZL=cell(1,nl); c.ZR=cell(1,nr);
c.F{end}=M.F; c.G{end}=M.H;
for i=nl:-1:1
    c.ZL{i}=c.F{i+1}*M.L{i};
    c.F{i}=c.ZL{i}.^2;
end
for i=nr:-1:1
    c.ZR{i}=M.R{i}*c.G{i+1};
    c.G{i}=c.ZR{i}.^2;
end
if ~strcmp(M.branch,'shallow'), c.A=c.F{1}*M.S; end
if updateMU, M=multiply(M,c,X,idx,Y,alpha); end
c=residuals(M,c,X,idx,Y,alpha);
end

function c=residuals(M,c,X,idx,Y,alpha)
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
        c.E=c.E+M.W*M.H;
        c.B=c.B+M.V*M.H(:,idx);
    end
end
if isfield(M,'accurate') && M.accurate
    compact=isfield(M,'compact') && M.compact;
    c.reconstruction=.5*squared(c.E,compact);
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
    gram=H*H';
    if ~deep
        cross=X*H';
    elseif isfield(c,'base')
        cross=-(c.base*H');
    else
        cross=X*H'-c.A*(G*H');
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
