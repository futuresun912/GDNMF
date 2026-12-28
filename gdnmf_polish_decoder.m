function [W,info]=gdnmf_polish_decoder(X,m,sweeps)
%GDNMF_POLISH_DECODER Optional HALS updates of W with all other factors fixed.
%   [W,info]=gdnmf_polish_decoder(X,m) takes a gdnmf_paper fit computed
%   on X. W replaces the linear decoder for reconstruction only. The model,
%   its history, the latent code and the class scores are left untouched.
if nargin<3, sweeps=2; end
validateattributes(sweeps,{'numeric'},{'positive','integer','finite','scalar'});
M=m.params; H=M.H;
assert(~strcmp(M.branch,'deep'),'The deep-only branch has no W.');
validateattributes(X,{'numeric'},{'2d','real','finite','nonnegative','nonsparse', ...
    'size',[size(M.W,1),size(H,2)]});
X=cast(X,class(H));
if strcmp(M.branch,'both')
    F=M.F;
    for j=numel(M.L):-1:1, F=(F*M.L{j}).^2; end
    target=X-(F*M.S)*m.G1;
else
    target=X;
end
% Sufficient statistics for the nonnegative linear subproblem.
cross=target*H'; gram=H*H'; W=M.W;
before=residual(target,W,H);
assert(abs(before-m.history(end,2))<=1e-6*max(1,before), ...
    'Use the training matrix in its original order and scale.');
for t=1:sweeps
    for k=1:size(H,1)
        if gram(k,k)>0
            W(:,k)=max(0,W(:,k)+(cross(:,k)-W*gram(:,k))/gram(k,k));
        end
    end
end
after=residual(target,W,H);
accept=isfinite(after) && after<=before;
if ~accept, W=M.W; after=before; end
info=struct('before',before,'after',after,'accepted',accept,'sweeps',sweeps, ...
    'loss',after+m.history(end,3));
end

function value=residual(target,W,H)
e=target-W*H;
u=double(e(:)); value=.5*dot(u,u);
end
