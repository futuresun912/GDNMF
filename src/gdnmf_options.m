function o=gdnmf_options(X,K)
%GDNMF_OPTIONS Non-spectral two-layer solver for X (features by samples).
% Pass the same X and K to gdnmf_paper. No labels or split enter this rule.
% Tall inputs retain the V17 two-way probe. For wider inputs use the
% cheaper observed-column probe and balance the total influence of each
% observed column in the supervised proposal. No change to Eq. (10).
validateattributes(X,{'numeric'},{'nonempty','2d','real','finite','nonnegative','nonsparse'});
assert(any(X(:)>0),'X must contain a positive entry.');
validateattributes(K,{'numeric'},{'real','finite','positive','scalar','integer','<=',size(X,2)});
% The grid sets the representation width only. For very small inputs the
% largest admissible rank may be below K. Keep all K readout classes.
widthKey=min(double(K),ceil(.7*ceil(.7*min(size(X)))));
if size(X,2)<size(X,1)
    o=gdnmf_v17_config(X,widthKey);
    return
end
o=gdnmf_v18_config(X,widthKey,'fast');
% Center both views. The two inverse temperatures are empirical, fixed
% across masks, random seeds, shortened chains and all four freeze states.
if isfield(o,'transfer_scale'), o=rmfield(o,'transfer_scale'); end
o.predict_radius=0;
o.stream_transfer=false;
o.transport(1)=12+4*strcmp(o.filter_view,'residual');
o.residual_view='error';
o.residual_logit=4;
o.balance_transport=true;
end
