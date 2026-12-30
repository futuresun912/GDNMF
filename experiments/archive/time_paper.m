function time_paper(folder,out,pairs)
%TIME_PAPER Compare an NMF pretraining sweep to the literal released algebra.
% Fixed starts, nonnegative inputs and identical widths. Time both updates
% and the stopping statistic, excluding data loading and the random draws.
if nargin<1, folder='data'; end
if nargin<2, out='paper_time.csv'; end
if nargin<3, pairs=6; end
validateattributes(pairs,{'numeric'},{'integer','positive','scalar'});
state=rng; restore=onCleanup(@()rng(state)); %#ok<NASGU>
fid=fopen(out,'w');assert(fid>=0); closeFile=onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'dataset,pair,first,literal_wall,gram_wall,literal_cpu,gram_cpu,errW,errH,errLoss,errLiteral\n');
for name={'Y','O','AR','C','P27'}
    id=name{1}; s=load(fullfile(folder,[id '.mat'])); A=s.X; [m,n]=size(A);
    k=ceil(.3*min(m,n)); tiny=cast(eps,class(A)); a2=sum(double(A(:)).^2);
    for t=0:pairs
        rng(191000+t,'twister'); W0=rand(m,k,class(A)); H0=rand(k,n,class(A));
        order=[1 2]; if mod(t,2)==0, order=[2 1]; end
        for j=order
            W=W0; H=H0; before=cputime; timer=tic;
            if j==1
                W=W.*((A*H')./(W*H*H'+tiny));
                H=H.*((W'*A)./(W'*W*H+tiny));
                loss(j)=double(norm(A-W*H,'fro'))^2;
            else
                % Include creation of the first Gram matrix. In an actual
                % multi-step fit the last H*H' can be reused for the next W.
                W=W.*((A*H')./(W*(H*H')+tiny));
                W(W<sqrt(realmin(class(A))))=0;
                C=W'*A; D=W'*W;
                H=H.*(C./(D*H+tiny)); H(H<sqrt(realmin(class(A))))=0;
                B=H*H';
                loss(j)=a2+sum(double(B(:)).*double(D(:)))-2*sum(double(C(:)).*double(H(:)));
                if loss(j)<sqrt(eps(class(A)))*a2, loss(j)=double(norm(A-W*H,'fro'))^2; end
            end
            wall(j)=toc(timer); cpu(j)=cputime-before;
            ws{j}=W; hs{j}=H;
        end
        % A large single-precision norm can lose accuracy in Octave.
        % Check both statistics against an untimed double residual.
        ref=norm(double(A)-double(ws{1})*double(hs{1}),'fro')^2;
        literal_error=abs(loss(1)-ref)/max(ref,eps);
        e=[norm(ws{1}-ws{2},'fro')/norm(ws{1},'fro'),norm(hs{1}-hs{2},'fro')/norm(hs{1},'fro'), ...
            abs(ref-loss(2))/max(ref,eps)];
        assert(all(e<1e-4),'Kernel parity check failed.');
        if t>0
            fprintf(fid,['%s,%d,%d' repmat(',%.12g',1,8) '\n'],id,t,order(1),wall,cpu,e,literal_error);
            if exist('OCTAVE_VERSION','builtin'), fflush(fid); end
        end
    end
end
end
