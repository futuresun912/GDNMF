function [M,c]=gdnmf_calibrate(M,X,idx,Y,memo)
%GDNMF_CALIBRATE Initialize readouts before differentiating Eq. (10).
% Start from constant positive rows and fit by nonnegative MU on the
% pretrained representation. Scale each branch to the data before adding.
hasDeep=~strcmp(M.branch,'shallow'); hasLinear=~strcmp(M.branch,'deep');
H=M.H; share=1/(hasDeep+hasLinear);
if nargin==5
    % Private batch start, valid only for identical data, seed and options.
    assert(hasDeep && hasLinear && nargout==2);
    M.S=memo.S; M.W=memo.W; c=memo.initial;
    M.U=share*fit_positive(Y,c.G{1}(:,idx),3);
    M.V=share*fit_positive(Y,H(:,idx),3);
    c.refresh_labels=true;
    return
end
% Optionally pass the two unchanged chains to the first objective call.
if nargout>1
    c.F=cell(1,numel(M.L)+1); c.G=cell(1,numel(M.R)+1);
    c.F{end}=M.F; c.G{end}=M.H;
    c.ZL=cell(1,numel(M.L)); c.ZR=cell(1,numel(M.R));
    c.calibrated=true;
end
if hasDeep
    F=M.F; G=H;
    for i=numel(M.L):-1:1
        Z=F*M.L{i}; F=Z.^2;
        if nargout>1, c.ZL{i}=Z; c.F{i}=F; end
    end
    for i=numel(M.R):-1:1
        Z=M.R{i}*G; G=Z.^2;
        if nargout>1, c.ZR{i}=Z; c.G{i}=G; end
    end
    A=F*M.S;
    % <X,A*G> and ||A*G||^2 without forming a large prediction.
    cross=X*G'; gram=G*G';
    scale=inner(A,cross)/max(inner(A,A*gram),realmin);
    if isfinite(scale) && scale>0, M.S=M.S*cast(share*scale,class(X)); end
    if nargout>1, c.A=F*M.S; end
    M.U=share*fit_positive(Y,G(:,idx),3);
end
if hasLinear
    M.W=share*fit_positive(X,H,3);
    M.V=share*fit_positive(Y,H(:,idx),3);
end
end

function s=inner(A,B)
s=dot(double(A(:)),double(B(:)));
end
function W=fit_positive(A,H,steps)
% One MU from all ones, followed by fixed-dictionary sweeps.
if isempty(A), W=zeros(0,size(H,1),class(H)); return; end
C=A*H'; D=H*H'; tiny=cast(eps,class(H));
W=bsxfun(@rdivide,C,sum(D,1)+tiny);
for j=2:steps, W=W.*(C./(W*D+tiny)); end
end
