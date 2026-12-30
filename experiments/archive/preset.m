function o=preset(name)
% Fixed development settings for each public matrix. No selection in a run.
% Preserve the original stopping rule for historical V1 experiment scripts.
o=struct('patience',1,'init','graph','guidance',1.2,'alpha',10,'decay_rate',.3, ...
    'max_iter',10,'pre_iter',7,'precision','single','tol',1e-5, ...
    'max_L_left',2,'max_L_right',2,'branch','both');
switch name
    case 'Y'
        o.geometry='log'; o.neighbors=5; o.decay_rate=.4;
    case 'O'
        o.geometry='cosine'; o.neighbors=6;
    case 'P27'
        o.geometry='contrast'; o.neighbors=30;
    case 'C'
        o.geometry='hellinger'; o.neighbors=8;
    case 'AR'
        o.geometry='residual'; o.neighbors=5; o.decay_rate=.5;
    otherwise
        error('Unknown dataset');
end
end
