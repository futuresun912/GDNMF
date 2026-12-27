function time_one(name,path,upstream,reps,out)
a=load(fullfile(path,[name '.mat']));
rng(110); j=randperm(numel(a.y)); y=double(a.y(j)); X=double(a.X(:,j));
rows=benchmark_legacy(X,y,max(y),upstream,reps);
disp(rows); disp(median(rows(:,1))/median(rows(:,2)))
dlmwrite(out,rows,'precision','%.9g');
end
