function a=gdnmf_pretrain(X,o,Hseed,Bseed)
%GDNMF_PRETRAIN Label-free first stage, Eqs. (11)-(16).
% Optional Hseed initializes only the coefficients of the last right NMF.
% Optional Bseed initializes only the first linear coefficient matrix B.
% Omit both seeds to use random coefficients. Optional identity_bridge
% solves B = S*G1 exactly. right_iter sets the final right sweep budget.
% V8 damping selects projected least-squares proposals. An optional
% root_warmup precedes one ordinary MU sweep on the original data.
% Optional stream_pretrain reuses the projected-ray gain for the loss.
% Factors use the same solves. Loss traces can differ by rounding.
if nargin<2, o=gdnmf_paper_config(); end
if nargin<3, Hseed=[]; end
if nargin<4, Bseed=[]; end
if isfield(o,'momentum')
    validateattributes(o.momentum,{'numeric'},{'real','scalar','nonnegative','<',1});
end
if isfield(o,'fast_products')
    validateattributes(o.fast_products,{'logical'},{'scalar'});
end
if isfield(o,'stream_pretrain')
    validateattributes(o.stream_pretrain,{'logical'},{'scalar'});
    assert(~o.stream_pretrain || isfield(o,'damping'),'Streamed losses require damped proposals.');
end
if isfield(o,'gram_checks')
    validateattributes(o.gram_checks,{'logical'},{'scalar'});
end
sketch=isfield(o,'sketch_start') && o.sketch_start;
if isfield(o,'sketch_start'), validateattributes(o.sketch_start,{'logical'},{'scalar'}); end
compress=false;
if isfield(o,'root_warmup')
    validateattributes(o.root_warmup,{'logical'},{'scalar'});
    compress=o.root_warmup;
    assert(~compress || isfield(o,'damping'),'Root warm-up requires damping.');
end
if isfield(o,'quarter_root')
    validateattributes(o.quarter_root,{'logical'},{'scalar'});
    assert(~o.quarter_root || (compress && ~sketch),'Choose one warm-up transform.');
end
assert(~sketch || compress,'Sketch initialization requires root warm-up.');
scaleWarm=false;
if isfield(o,'scale_warmup')
    validateattributes(o.scale_warmup,{'logical'},{'scalar'});
    scaleWarm=o.scale_warmup;
    assert(~scaleWarm || compress,'Row scaling requires root_warmup.');
end
if isfield(o,'damping')
    validateattributes(o.damping,{'numeric'},{'scalar','real','finite','positive'});
    assert(~isfield(o,'momentum') || o.momentum==0, ...
        'Choose damped least squares or MU momentum separately.');
end
if isfield(o,'right_iter')
    validateattributes(o.right_iter,{'numeric'},{'scalar','positive','integer','finite'});
end
if ~isfield(o,'identity_bridge'), identity=false; else, identity=o.identity_bridge; end
validateattributes(identity,{'logical'},{'scalar'});
validateattributes(X,{'numeric'},{'2d','nonempty','real','finite','nonnegative','nonsparse'});
assert(any(strcmp(o.precision,{'single','double'})));
for name={'left','right','pre_iter'}
    validateattributes(o.(name{1}),{'numeric'},{'scalar','positive','integer','finite'});
end
validateattributes(o.seed,{'numeric'},{'scalar','integer','nonnegative','<=',2^32-1});
validateattributes(o.decay_rate,{'numeric'},{'scalar','real','finite','positive','<=',1});
validateattributes(o.pre_tol,{'numeric'},{'scalar','real','finite','nonnegative'});
X=cast(X,o.precision); assert(all(isfinite(X(:))) && any(X(:)>0));
state=rng; guard=onCleanup(@()rng(state)); %#ok<NASGU>
rng(o.seed,'twister');
r=o.decay_rate; k=ceil(min(size(X))*r);
width=zeros(1,max(o.left,o.right)); width(1)=k;
for i=2:numel(width), width(i)=ceil(width(i-1)*r); end
if ~isempty(Bseed)
    validateattributes(Bseed,{'numeric'},{'real','finite','nonnegative','nonsparse','size',[k,size(X,2)]});
    Bseed=cast(Bseed,o.precision);
    assert(all(isfinite(Bseed(:))) && any(Bseed(:)>0));
end
if ~isempty(Hseed)
    validateattributes(Hseed,{'numeric'},{'real','finite','nonnegative','nonsparse', ...
        'size',[width(o.right),size(X,2)]});
    Hseed=cast(Hseed,o.precision);
    assert(all(isfinite(Hseed(:))) && any(Hseed(:)>0));
end
% Retain the input by copy-on-write so a same-shape permutation cannot
% silently reuse coefficients from the wrong observations.
a=struct('input',X,'width',width,'size',size(X),'warm',~isempty(Hseed)||~isempty(Bseed),'opts',o);
a.F=cell(1,o.left); a.G=cell(1,o.right);
a.L=cell(1,o.left-1); a.R=cell(1,o.right-1);
a.trace=cell(1,o.left+o.right);
if compress
    % Compress intensities only to initialize the first subproblem.
    % A normal MU sweep then fits X, with a separate trace since the
    % warm-up and the linear fit have different reconstruction targets.
    if isfield(o,'quarter_root') && o.quarter_root
        Z=X.^.25;
    else
        Z=sqrt(X);
    end
    if scaleWarm
        Z=bsxfun(@rdivide,Z,max(std(Z,0,2),.01));
    end
    if sketch && isempty(Bseed)
        Bseed=gdnmf_sketch_start(Z,k);
        a.sketched=~isempty(Bseed);
    end
    [F,B,a.warmup_trace]=factor(Z,k,o,Bseed);
    clear Z
    tiny=cast(eps,class(X));
    if isfield(o,'gram_checks') && o.gram_checks
        % Reuse the products from the MU step for both trial losses.
        energy=sqenergy(X);
        cross=X*B'; fit=F*(B*B');
        before=energy+inner(F,fit)-2*inner(F,cross);
        V=F.*(cross./(fit+tiny));
        cross=V'*X; D=V'*V;
        C=B.*(cross./(D*B+tiny));
        after=energy+inner(D,C*C')-2*inner(C,cross);
        if ambiguous(before,after,energy,class(X))
            before=double(norm(X-F*B,'fro'))^2;
            after=double(norm(X-V*C,'fro'))^2;
        end
        clear cross fit
    else
        before=double(norm(X-F*B,'fro'))^2;
        V=F.*((X*B')./(F*(B*B')+tiny));
        C=B.*((V'*X)./((V'*V)*B+tiny));
        after=double(norm(X-V*C,'fro'))^2;
    end
    if isfinite(after) && after<=before
        F=V; B=C; a.trace{1}=after;
    else
        a.trace{1}=[];
    end
    a.linear_initial=before;
    a.F{1}=F;
else
    [a.F{1},B,a.trace{1}]=factor(X,k,o,Bseed);
end
start=[]; if o.right==1, start=Hseed; end
if identity
    % B already has exactly k nonnegative rows. I*B attains zero
    % residual in this square subproblem. S is trainable in refinement.
    assert(isempty(start),'An exact bridge cannot also fix a first-layer seed.');
    a.S=eye(k,class(B)); a.G{1}=B; a.trace{2}=[];
else
    [a.S,a.G{1},a.trace{2}]=factor(B,k,o,start);
end
clear B
for i=2:o.left
    [a.F{i},a.L{i-1},a.trace{i+1}]=factor(sqrt(a.F{i-1}),width(i),o,[]);
end
for i=2:o.right
    start=[]; if i==o.right, start=Hseed; end
    options=o;
    if i==o.right && isfield(o,'right_iter'), options.pre_iter=o.right_iter; end
    [a.R{i-1},a.G{i},a.trace{o.left+i}]=factor(sqrt(a.G{i-1}),width(i),options,start);
end
end

function [W,H,trace]=factor(A,k,o,H)
% Same MU products as the released my_nmf, associated through k-by-k
% Gram matrices. Compute ||A-WH||^2 using products already needed by MU.
[m,n]=size(A); W=rand(m,k,class(A));
if isempty(H), H=rand(k,n,class(A)); end
if isfield(o,'damping')
    [W,H,trace]=projected(A,W,H,o);
    return
end
trace=zeros(o.pre_iter,1);
tiny=cast(eps,class(A));
% Avoid slow subnormal products during long single-precision runs.
% The cutoff is about 1e-19 (single) or 1e-154 (double).
cutoff=sqrt(realmin(class(A)));
a2=sum(double(A(:)).^2); gram=H*H';
% Optional extrapolation only changes the input to an ordinary MU
% sweep. Reject any extrapolated sweep that increases the residual.
momentum=0;
if isfield(o,'momentum'), momentum=o.momentum; end
if momentum>0, prevW=W; prevH=H; end
for t=1:o.pre_iter
    boost=momentum>0 && t>1;
    if momentum>0, lastW=W; lastH=H; end
    if boost
        W=max(.1*W,W+momentum*(W-prevW));
        H=max(.1*H,H+momentum*(H-prevH));
        gram=H*H';
    end
    while true
        W=W.*((A*H')./(W*gram+tiny));
        W(W<cutoff)=0;
        C=W'*A; D=W'*W;
        H=H.*(C./(D*H+tiny));
        H(H<cutoff)=0; gram=H*H';
        value=a2+sum(double(gram(:)).*double(D(:)))-2*sum(double(C(:)).*double(H(:)));
        if value<sqrt(eps(class(A)))*a2
            value=double(norm(A-W*H,'fro'))^2;
        end
        if ~boost || (isfinite(value) && value<=trace(t-1)), break; end
        W=lastW; H=lastH; gram=H*H'; boost=false;
    end
    assert(isfinite(value),'NMF pretraining diverged. Check the input scale.');
    if momentum>0
        if t>1 && value>trace(t-1)
            W=lastW; H=lastH; t=t-1; break
        end
        prevW=lastW; prevH=lastH;
    end
    trace(t)=value;
    if t>1 && abs(value-trace(t-1))<o.pre_tol*trace(t-1), break; end
end
trace=trace(1:t);
end

function [W,H,trace]=projected(A,W,H,o)
% One randomized start. Damping is used only to propose updates.
% Score each full sweep on the unregularized subproblem and reject
% increases. The identity bridge is still handled by the caller.
trace=zeros(o.pre_iter,1); count=0;
gram=H*H';
stream=isfield(o,'stream_pretrain') && o.stream_pretrain;
previousRay=false;
checks=isfield(o,'gram_checks') && o.gram_checks;
if checks
    energy=sqenergy(A);
    cross=A*H';
    last=energy+inner(W,W*gram)-2*inner(W,cross);
else
    energy=sum(double(A(:)).^2);
    last=double(norm(A-W*H,'fro'))^2;
end
for t=1:o.pre_iter
    if ~checks || t>1, cross=A*H'; end
    V=solve_rows(cross,gram,o.damping,false,stream);
    scale=sqrt(sum(V.^2,1)); scale(scale==0)=1;
    V=bsxfun(@rdivide,V,scale);
    cross=V'*A; D=V'*V;
    if isfield(o,'fast_products') && o.fast_products
        [B,ray]=solve_rows(cross,D,o.damping,true,stream);
    else
        [B,ray]=solve_rows(cross',D,o.damping,false,stream); B=B';
    end
    if stream
        % Each projected column minimizes its error along a nonnegative
        % ray. For gain g = num/den its contribution is -g*num. Reuse
        % this scalar reduction and re-evaluate any close decision.
        loss=energy-ray;
    end
    % Preserve the usual Gram checks near cancellation, rejection or
    % early stopping. Refresh the previous loss too if it used a ray.
    check=~stream || ambiguous(last,loss,energy,class(A)) || ...
        abs((last-loss)-o.pre_tol*last)<=sqrt(eps(class(A)))*energy;
    if check || t<o.pre_iter, G=B*B'; end
    if check
        if previousRay
            last=energy+inner(gram,W'*W)-2*inner(W'*A,H);
            trace(t-1)=last;
        end
        loss=energy+dot(double(G(:)),double(D(:)))-2*dot(double(cross(:)),double(B(:)));
    end
    if t==1 && checks && ambiguous(last,loss,energy,class(A))
        last=double(norm(A-W*H,'fro'))^2;
    end
    if loss<sqrt(eps(class(A)))*energy || abs(loss-last)<sqrt(eps(class(A)))*energy
        % Near cancellation, compare explicit residuals in the same precision.
        loss=double(norm(A-V*B,'fro'))^2;
    end
    if ~isfinite(loss) || loss>last || (energy>0 && ~any(B(:))), break; end
    previousRay=~check;
    W=V; H=B; count=t; trace(t)=loss;
    if t<o.pre_iter, gram=G; end
    if last-loss<o.pre_tol*last, break; end
    last=loss;
end
trace=trace(1:count);
end

function [P,ray]=solve_rows(C,G,damping,columns,stream)
% Project a damped least-squares proposal onto the nonnegative orthant,
% then minimize the original row residual along each projected ray.
D=G; ii=1:size(G,1)+1:numel(G);
lambda=max(realmin(class(G)),damping*mean(G(ii)));
D(ii)=G(ii)+lambda;
if columns
    % Solve the transposed problem in its native column layout. This
    % avoids four large transposes. Floating-point association can differ.
    P=max(0,D\C);
    den=sum(P.*(G*P),1);
    num=sum(P.*C,1);
else
    P=max(0,(D\C')');
    den=sum(P.*(P*G),2);
    num=sum(P.*C,2);
end
gain=zeros(size(num),class(num));
use=den>0; gain(use)=num(use)./den(use);
P=bsxfun(@times,P,gain);
ray=[];
if stream && nargout>1
    ray=dot(double(gain(:)),double(num(:)));
end
end

function value=sqenergy(A)
x=double(A(:));
value=dot(x,x);
end

function B=gdnmf_sketch_start(Z,k)
%GDNMF_SKETCH_START Random sketch of a tall pretraining matrix.
% Center each feature, sketch, then shift each sample by its smallest
% projected coordinate. The training data and loss are unchanged.
% Return [] for a degenerate sketch so factor() draws ordinary coefficients.
B=[];
if k<2 || size(Z,2)<2, return; end
if all(all(bsxfun(@eq,Z,Z(:,1)))), return; end
Q=bsxfun(@minus,Z,mean(Z,2));
R=randn(k,size(Q,1),class(Q))*Q;
B=max(0,bsxfun(@minus,R,min(R,[],1)));
s=norm(B,'fro');
if ~(s>0 && isfinite(s)), B=[]; return; end
B=B*(sqrt(numel(B))/max(1,s));
end

function v=inner(A,B)
v=dot(double(A(:)),double(B(:)));
end

function flag=ambiguous(before,after,energy,precision)
% Fall back near cancellation, non-finiteness, or a close decision.
tol=sqrt(eps(precision));
flag=~isfinite(before+after) || min(before,after)<=tol*energy || ...
    abs(before-after)<=tol*max([energy before after]);
end
