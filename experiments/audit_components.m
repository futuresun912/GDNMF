function audit_components(folder,path)
%AUDIT_COMPONENTS Compare the eigensolvers, holding the graph fixed.
if nargin<1, folder='data'; end
if nargin<2, path='components.csv'; end
fid=fopen(path,'w'); assert(fid>=0,'Cannot open the audit output.');
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,whitening,preserve,connected,stationary,rank,residual\n');
for key={'O','P27'}
    id=key{1};
    d=load(fullfile(folder,[id '.mat'])); K=max(d.y(:));
    o=gdnmf_v7_config(d.X,K);
    for w=[.25 .30 .20]
        o.whitening=w;
        for keep=[false true]
            o.preserve_components=keep;
            [~,s]=gdnmf_spectral(d.X,K,o);
            if keep, assert(s.stationary>=min(s.connected,s.rank)); end
            fprintf(fid,'%s,%.2f,%d,%d,%d,%d,%.12g\n',id,w,keep,s.connected, ...
                    s.stationary,s.rank,s.residual);
        end
    end
end
end
