function test_calibration_v11()
%TEST_CALIBRATION_V11 Compare every count to explicitly thresholded decisions.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(8829,'twister');
native=exist('mlpc_counts_v11_mex','file')==3;
for dims={[1 1],[1 6],[27 1],[70 21],[180 91],[1200 101]}
    n=dims{1}(1);l=dims{1}(2);
    y=double(rand(n,l)<.25);u=double(rand(67,l)<.25);
    s=.2*randn(n,l);
    s(1,:)=-1;
    if n>=3
        s(2,:)=.05;s(3,:)=.65;
    end
    for force=[true false]
        u(:,1)=1;if ~force,u(1,:)=0;end
        [r,q,m]=mlpc_calibrate(u,s,y,false);
        [t,b,a]=mlpc_calibrate(sparse(u),sparse(s),sparse(y),true);
        assert(isequaln(r,t)&&isequaln(q,b)&&isequaln(a,m));
        if ~native,continue;end
        grid=bsxfun(@times,.3+rand(l,1),[.05 .05 .15 .33 .5 .65]);
        if n>1,grid(1,1:2)=.01;end
        [N,T,P,U]=mlpc_counts_v11_mex(s,y,grid,force);
        for j=1:size(grid,2)
            rule=struct('threshold',grid(:,j)','atleastone',force);
            h=mlpc_decide(s,rule);tp=h.*y;
            assert(isequal(N(:,j),sum(h,2))&&isequal(T(:,j),sum(tp,2)));
            assert(isequal(P(:,j),sum(h,1)')&&isequal(U(:,j),sum(tp,1)'));
        end
    end
end
fprintf('PASS V11 validation grids, threshold ties, forced labels and all count arrays. Native = %d\n',native);
end
