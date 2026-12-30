function setup_gdnmf()
%SETUP_GDNMF Add the solver and experiment folders for this session.
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'src'),fullfile(root,'src','config'), ...
    fullfile(root,'src','legacy'),fullfile(root,'experiments'), ...
    fullfile(root,'experiments','archive'),fullfile(root,'tests'));
end
