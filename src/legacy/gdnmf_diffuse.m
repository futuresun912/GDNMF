function B=gdnmf_diffuse(P,S,steps,restart)
%GDNMF_DIFFUSE Propagate an n-by-K matrix of seeds on a row-stochastic graph.
% Transpose once to accumulate contiguous class vectors for each sparse edge.
T=P'; D=S'; B=D;
for j=1:steps
    B=(1-restart)*(B*T)+restart*D;
end
B=B';
end
