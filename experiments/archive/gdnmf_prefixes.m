function a=gdnmf_prefixes(X,o)
% Pretraining draws all left factors before the right factors. Growing
% both chains at once would change the start of the depth-two right fit.
% Grow the right chain with left depth two, then append the independent
% left extension. Use the actual decay widths even when smaller than K.
assert(o.left==2 && o.right==2 && o.right_iter==o.pre_iter);
r=o; r.right=5; a=gdnmf_pretrain(X,r);
l=o; l.left=5; l.right=1; c=gdnmf_pretrain(X,l);
assert(isequal(a.F,c.F(1:2)) && isequal(a.G{1},c.G{1}) && isequal(a.S,c.S));
a.F=c.F; a.L=c.L; a.opts.left=5;
a.trace=[c.trace,a.trace(4:end)];
end
