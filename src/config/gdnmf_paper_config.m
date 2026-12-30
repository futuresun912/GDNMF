function o=gdnmf_paper_config()
%GDNMF_PAPER_CONFIG Settings for the two-stage solver (IJCAI 2023/499).
% The supplement uses r=.3 and alpha=100 for the depth comparison.
% Iteration caps and relative tolerances come from the released routines.
o=struct('decay_rate',.3,'alpha',100,'left',2,'right',2,'branch','both', ...
    'pre_iter',300,'max_iter',300,'pre_tol',1e-4,'tol',1e-4, ...
    'step',.01,'seed',17,'precision','single');
end
