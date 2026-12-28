function [loss,d,cache,M] = gdnmf_objective(M,X,idx,Y,alpha,cache,forwardOnly,updateMU)
%GDNMF_OBJECTIVE Equation (10), and its derivative at one common iterate.
% X is p by n. Y contains ONLY the labeled columns, in idx order.
% Optional cache must correspond to exactly this model and batch.
% Optional updateMU performs (24)-(26) after rebuilding the chains.
% Request the fourth output in that case. It is the state scored below.
if nargin<8, updateMU=false; end
if updateMU, assert(isempty(cache) && nargout==4,'MU requires a fresh pass and updated parameters.'); end
if nargin<6 || isempty(cache)
    [cache,M]=forward(M,X,idx,Y,alpha,updateMU);
end
loss=cache.loss;
if nargout<2 || (nargin>=7 && forwardOnly), d=[]; return; end
d = M;
E=cache.E; B=cache.B;
F=cache.F; G=cache.G;
if ~strcmp(M.branch,'shallow')
    J=E*G{1}';
    d.S=F{1}'*J;
    a=J*M.S';
    for l=1:numel(M.L)
        z=a.*(2*cache.ZL{l});
        d.L{l}=F{l+1}'*z;
        a=z*M.L{l}';
    end
    d.F=a;
    b=cache.A'*E;
    if ~isempty(idx)
        d.U=B*G{1}(:,idx)';
        b(:,idx)=b(:,idx)+M.U'*B;
    end
    for l=1:numel(M.R)
        z=b.*(2*cache.ZR{l});
        d.R{l}=z*G{l+1}';
        b=M.R{l}'*z;
    end
else
    b=zeros(size(M.H),class(X));
end
if ~strcmp(M.branch,'deep')
    d.W=E*M.H';
    b=b+M.W'*E;
    if ~isempty(idx)
        d.V=B*M.H(:,idx)';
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
if strcmp(M.branch,'shallow')
    c.E=M.W*M.H-X;
    c.B=M.V*M.H(:,idx)-Y;
else
    c.E=c.A*c.G{1}-X;
    c.B=M.U*c.G{1}(:,idx)-Y;
    if ~strcmp(M.branch,'deep')
        c.E=c.E+M.W*M.H;
        c.B=c.B+M.V*M.H(:,idx);
    end
end
c.reconstruction=.5*double(norm(c.E,'fro'))^2;
c.supervision=.5*double(alpha)*double(norm(c.B,'fro'))^2;
c.loss=c.reconstruction+c.supervision;
c.B=alpha*c.B;
end

function M=multiply(M,c,X,idx,Y,alpha)
% Compact Q Q' products via observed columns, with fresh U for the V step.
% W denominator is evaluated through narrow Gram products.
deep=~strcmp(M.branch,'shallow'); linear=~strcmp(M.branch,'deep');
H=M.H; G=c.G{1}; tiny=cast(eps,class(X));
if linear
    D=M.W*(H*H');
    if deep, D=D+c.A*(G*H'); end
    M.W=M.W.*((X*H')./(D+tiny));
end
if isempty(idx) || alpha==0, return; end
H=H(:,idx); G=G(:,idx);
if deep
    pred=M.U*G;
    if linear, pred=pred+M.V*H; end
    M.U=M.U.*((Y*G')./(pred*G'+tiny));
end
if linear
    pred=M.V*H;
    if deep, pred=pred+M.U*G; end
    M.V=M.V.*((Y*H')./(pred*H'+tiny));
end
end
