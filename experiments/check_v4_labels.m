function check_v4_labels(folder,out)
%CHECK_V4_LABELS Rename observed class IDs on Yale without changing samples.
if nargin<1, folder='data'; end
if nargin<2, out='v4_labels.csv'; end
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
s=load(fullfile(folder,'Y.mat')); X=s.X; K=max(s.y); n=numel(s.y);
rng(121001,'twister'); p=randperm(n); J=p(1:ceil(.1*n)); y=s.y(J);
fid=fopen(out,'w'); assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'version,initial_gram_change,final_gram_change,score_error,acc0,nmi0,purity0,acc_rev,nmi_rev,purity_rev\n');
for version=3:4
    if version==3
        o=gdnmf_v3_config(X,K,'Y'); solver=@gdnmf_v3;
    else
        o=gdnmf_v4_config(X,K,'Y'); solver=@gdnmf_v4;
    end
    o.seed=131001;
    [H,m]=solver(X,J,y,K,o); [Hr,mr]=solver(X,J,K+1-y,K,o);
    [~,S]=gdnmf_predict(m); [~,T]=gdnmf_predict(mr);
    err=max(max(abs(S-flipud(T))));
    a=gdnmf_evaluate(m.init,s.y,K,10,141001,J,96);
    b=gdnmf_evaluate(mr.init,s.y,K,10,141001,J,96);
    fprintf(fid,['v%d' repmat(',%.12g',1,9) '\n'],version,relative(m.init,mr.init),relative(H,Hr),err,a,b);
    if version==4, assert(isequal(H,Hr) && isequal(m.init,mr.init) && err==0); end
end
end

function change=relative(A,B)
A=double(A); B=double(B);
A=bsxfun(@minus,A,mean(A,2)); B=bsxfun(@minus,B,mean(B,2));
G=A'*A; change=norm(G-B'*B,'fro')/max(norm(G,'fro'),eps);
end
