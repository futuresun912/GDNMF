function Z=gdnmf_response(M,c,D,o,idx)
%GDNMF_RESPONSE Project the residual onto the proposed transform changes.
% Columns of each view are the projections of one sample's residual or
% activation derivative onto the feasible motion of the learned map.
% The step is a fixed probe scale, independent of line search or replay.
Z={};
if ~o.freeze_left && ~isempty(M.F)
    dF=min(M.F,o.step*D.F);
    Z{end+1}=normalize_view(dF'*c.E);
end
if ~o.freeze_right && ~isempty(M.R)
    dR=min(M.R{1},o.step*D.R{1});
    Z{end+1}=normalize_view(dR'*(c.basis_error.*(2*c.ZR{1})));
end
for i=1:numel(Z), Z{i}=sqrt(o.response_gain)*Z{i}; end
if ~isempty(Z) && numel(idx)*size(M.H,2)<=2^22
    gram=zeros(numel(idx),size(M.H,2),class(M.H));
    for i=1:numel(Z)
        z=Z{i}; gram=gram+z(:,idx)'*z;
    end
    Z=gram;
end
end

function a=normalize_view(a)
a=bsxfun(@minus,a,mean(a,2));
a=bsxfun(@rdivide,a,max(sqrt(sum(a.^2,1)),sqrt(realmin(class(a)))));
a(~isfinite(a))=0;
end
