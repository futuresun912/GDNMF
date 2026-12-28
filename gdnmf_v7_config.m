function o=gdnmf_v7_config(X,K)
%GDNMF_V7_CONFIG Two-layer fit with the V6 width rule and a compact cache.
% Call gdnmf_start(X,K,o,'early') for the optional spectral initializer.
% Using gdnmf_pretrain(X,o) directly retains random starts.
o=gdnmf_v6_config('fast',X,K);
o.whitening=.20; o.preserve_components=true;
o.pre_iter=4; o.right_iter=24;
o.identity_bridge=true; o.compact=true;
end
