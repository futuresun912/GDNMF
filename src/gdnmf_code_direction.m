function [proposal,stats,kernel,raw]=gdnmf_code_direction(M,c,g,idx,policy,pool,kernel,raw)
%GDNMF_CODE_DIRECTION Balanced trial for the final code in Eq. (10).
% Inputs are the current model, its forward cache, the full derivative
% with respect to H, and observed columns only. No target is added.
% stats = [reconstruction norm, supervision norm, fallback flag].
if nargin<8, raw=[]; end
if nargin<7, kernel=[]; end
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
    % Supervision enters through the observed derivative only.
    % local_only is a matched control with no cross-sample transfer.
    % Translation of all samples cannot improve the k-means distances.
    % Remove the shared component only from the transported derivative,
    % after separating out the exact supervision term above. Neither the
    % slope test nor the target loss is changed.
    if isfield(M,'center_observed') && M.center_observed
        v=bsxfun(@minus,v,mean(v,1));
        v=bsxfun(@minus,v,mean(v,2));
    end
    mix=5;
    if isfield(M,'transfer_scale'), mix=10; end
    if isfield(M,'balance_transport') && M.balance_transport
        mix=policy(3);
        delta=gdnmf_balanced_transfer(H,c.E,idx,v,[policy(1),M.residual_logit]);
    elseif nargin>=5 && ~isempty(policy)
        mix=policy(3);
        Z=H; deep=[]; weight=policy(2);
        if isfield(M,'predict_radius') && M.predict_radius>0
            % Only the angular part changes cosine to first order. rec is
            % the reconstruction derivative through BOTH trained chains
            % and W. Use a temporary nonnegative probe, never score it.
            radial=sum(H.*rec,1)./max(sum(H.^2,1),realmin(class(H)));
            P=rec-bsxfun(@times,H,radial);
            sizeP=norm(P,'fro');
            if sizeP>sqrt(eps(class(H)))*stats(1)
                Z=max(0,H-(M.predict_radius*norm(H,'fro')/sizeP)*P);
            end
        end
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
        if isfield(M,'residual_view')
            % Add a second cosine between centered residuals or their
            % derivatives. rec excludes the direct observed-label term.
            % The coefficients act on logits, before the single softmax.
            switch M.residual_view
            case 'error'
                deep=c.E;
            case 'basis'
                if strcmp(M.branch,'shallow')
                    deep=rec;
                elseif isfield(c,'basis_error')
                    deep=c.basis_error;
                else
                    deep=c.A'*c.E;
                end
            case 'code'
                deep=rec;
            end
            deep=bsxfun(@minus,deep,mean(deep,2));
            policy(1)=policy(1)+M.residual_logit;
            weight=M.residual_logit/policy(1);
        end
        stream=isfield(M,'stream_transfer') && M.stream_transfer;
        extra=[];
        if isfield(c,'response'), extra=c.response; end
        delta=gdnmf_transfer(Z,idx,v,policy(1),256,deep,weight,pool,stream,extra);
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
    if isfield(M,'filter_view')
        local=strcmp(M.filter_view,'residual');
        if local, source=c.E; else, source=H; end
        if isfield(M,'stationary') && M.stationary
            if nargout>3
                [delta,kernel,raw]=gdnmf_filter_direction(delta,source,local,M.filter_gain,M.filter_limit,kernel,raw);
            else
                [delta,kernel]=gdnmf_filter_direction(delta,source,local,M.filter_gain,M.filter_limit,kernel,raw);
            end
        else
            delta=gdnmf_filter_direction(delta,source,local,M.filter_gain,M.filter_limit);
        end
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
