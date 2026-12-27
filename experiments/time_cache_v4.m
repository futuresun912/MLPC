function time_cache_v4(out)
%TIME_CACHE_V4 Matched CPU times for frozen and ordinary V4 batch scoring.
% Each pair uses the same fitted model and the same query rows. No I/O
% or training is timed. One-time compilation is reported separately.
if nargin<1,out=fullfile('rerun','v4');end
root=fileparts(fileparts(mfilename('fullpath')));
if ~exist(out,'dir'),mkdir(out);end
f=fopen(fullfile(out,'cache_speed.csv'),'w');assert(f>=0);
clean=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,block,split,batch,trials,prepare_cpu_s,ordinary_cpu_s,cached_cpu_s,ratio,score_error,decision_changes\n');
for key={'birds','emotions','genbase','medical','yeast','rcv1s2'}
    ds=key{1};d=load(fullfile(root,'data',[ds '.mat']),'X');
    [~,~,T]=v4_split(ds,1,'main',size(d.X,1));
    p=fit_v4(ds,1,'main');
    t=cputime;fast=compile_v4(p);prep=cputime-t;
    for batch=[1 32]
        Q=d.X(T(1:batch),:);
        [ref,href]=predict_v4(p,Q);[cur,hcur]=fast(Q);
        err=max(abs(ref(:)-cur(:)));changes=nnz(href~=hcur);
        assert(err==0&&changes==0);
        times=zeros(4,2);
        for rep=1:4
            order=1:2;if mod(rep,2)==0,order=2:-1:1;end
            for k=order
                t=cputime;
                if k==1,[s,h]=predict_v4(p,Q);else,[s,h]=fast(Q);end
                times(rep,k)=cputime-t;
                assert(isequal(s,ref)&&isequal(h,href));
            end
        end
        v=median(times,1);
        fprintf(f,'%s,main,1,%d,4,%.12g,%.12g,%.12g,%.12g,%.12g,%d\n',ds,batch,prep,v(1),v(2),v(1)/v(2),err,changes);
        fprintf('%s %d rows speedup %.3fx\n',ds,batch,v(1)/v(2));
    end
    clear p fast
end
end
