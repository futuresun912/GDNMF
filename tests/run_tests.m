function run_tests()
%RUN_TESTS Run every local MATLAB or Octave test in filename order.
% From the repository root call setup_gdnmf followed by run_tests.
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
root=fileparts(mfilename('fullpath'));
files=dir(fullfile(root,'test_*.m'));
names=sort({files.name});
assert(~isempty(names),'No local test suites found.');
for j=1:numel(names)
    [~,fn]=fileparts(names{j});
    assert(strcmpi(fileparts(which(fn)),root),'Unexpected test path for %s.',fn);
    fprintf('[%d/%d] %s\n',j,numel(names),fn);
    feval(fn);
end
fprintf('Passed all %d MATLAB/Octave test suites.\n',numel(names));
end
