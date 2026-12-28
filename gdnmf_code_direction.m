function [proposal,stats]=gdnmf_code_direction(M,c,g,idx,policy,pool)
%GDNMF_CODE_DIRECTION Balanced trial for the final code in Eq. (10).
% Inputs are the current model, its forward cache, the full derivative
% with respect to H, and observed columns only. No target is added.
% stats = [reconstruction norm, supervision norm, fallback flag].
if nargin<6, pool=[]; end
H=M.H; rec=g;
if ~isempty(idx)
    % The cached label residual already includes alpha.
    if strcmp(M.branch,'shallow')
        v=M.V'*c.B;
    else
        v=M.U'*c.B;
        for j=1:numel(M.R)
            v=M.R{j}'*(v.*(2*c.ZR{j}(:,idx)));
        end
        if strcmp(M.branch,'both'), v=v+M.V'*c.B; end
    end
    rec(:,idx)=rec(:,idx)-v;
    supNorm=norm(v,'fro');
else
    supNorm=0;
end
stats=[double(norm(rec,'fro')),double(supNorm),0];
if isempty(idx)
    % Keep the original direction when no label gradient is available.
    proposal=g;
    return
end
% Suppress the common component while retaining some radial motion.
proposal=bsxfun(@minus,rec,.98*mean(rec,1));
% Project the reconstruction proposal tangent to the row spheres.
% This limits first-order changes in the energy of each latent direction.
if isfield(M,'row_tangent') && M.row_tangent
    gain=sum(proposal.*H,2)./max(sum(H.^2,2),1e-12);
    proposal=proposal-bsxfun(@times,H,gain);
end
if supNorm>0
    % Both variants use only the observed derivative and current H.
    % local_only is a matched control with no cross-sample transfer.
    mix=5;
    if isfield(M,'transfer_scale'), mix=10; end
    if nargin>=5 && ~isempty(policy)
        mix=policy(3);
        Z=H; deep=[]; weight=policy(2);
        if weight>0 && ~strcmp(M.branch,'shallow')
            % diag(A'*A) gives a scale-invariant diagonal metric on G1.
            % No feature-by-sample reconstruction or Gram matrix is needed.
            scale=sqrt(sum(c.A.^2,1))';
            deep=bsxfun(@times,c.G{1},scale);
        else
            weight=0;
        end
        if ~isfield(M,'transfer_scale')
            Z=bsxfun(@minus,Z,mean(Z,2));
            if weight>0, deep=bsxfun(@minus,deep,mean(deep,2)); end
        end
        delta=gdnmf_transfer(Z,idx,v,policy(1),256,deep,weight,pool);
    elseif isfield(M,'local_only') && M.local_only
        delta=zeros(size(H),class(H));
        delta(:,idx)=bsxfun(@minus,v,mean(v,1));
    elseif isfield(M,'transfer_scale')
        delta=gdnmf_transfer(H,idx,v,M.transfer_scale);
    else
        % Right multiplication by I+C'*C through two narrow products.
        C=bsxfun(@minus,H,mean(H,2));
        C=bsxfun(@rdivide,C,max(sqrt(sum(C.^2,1)),1e-8));
        v=bsxfun(@minus,v,mean(v,1));
        delta=(v*C(:,idx)')*C;
        delta(:,idx)=delta(:,idx)+v;
    end
    a=norm(proposal,'fro'); b=norm(delta,'fro');
    if b>0, proposal=proposal+(mix*a/b)*delta; end
end
% Mixing the two derivatives can spoil descent. Check the feasible
% direction, then backtrack on the original joint loss in gdnmf_paper.
proposal(H==0 & proposal>0)=0;
slope=dot(proposal(:),g(:));
if ~isfinite(slope) || slope<=0
    proposal=g;
    stats(3)=1;
end
end
