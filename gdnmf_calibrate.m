function M=gdnmf_calibrate(M,X,idx,Y)
%GDNMF_CALIBRATE Initialize readouts before differentiating Eq. (10).
% Start from constant positive rows and fit by nonnegative MU on the
% pretrained representation. Scale each branch to the data before adding.
hasDeep=~strcmp(M.branch,'shallow'); hasLinear=~strcmp(M.branch,'deep');
H=M.H; share=1/(hasDeep+hasLinear);
if hasDeep
    F=M.F; G=H;
    for i=numel(M.L):-1:1, F=(F*M.L{i}).^2; end
    for i=numel(M.R):-1:1, G=(M.R{i}*G).^2; end
    A=F*M.S;
    % <X,A*G> and ||A*G||^2 without forming a large prediction.
    cross=X*G'; gram=G*G';
    scale=inner(A,cross)/max(inner(A,A*gram),realmin);
    if isfinite(scale) && scale>0, M.S=M.S*cast(share*scale,class(X)); end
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
