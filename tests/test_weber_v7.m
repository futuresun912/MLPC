function test_weber_v7()
%TEST_WEBER_V7 Compare the opt-in loop to MATLAB on the same Gram geometry.
% Called by build_weber_v7. Can also test the no-compiler fallback directly.
state=rng;restore=onCleanup(@()rng(state)); %#ok<NASGU>
rng(2707,'twister');
native=exist('mlpc_weber_v7_mex','file')==3;
n=23;d=13;r=4;
for item={[1 1 1],[1 5 10],[9 5 3],[32 7 20],[128 16 4],[129 5 5],[5 17 8],[3 1 129]}
    a=item{1};batch=a(1);k=a(2);s=a(3);
    m=struct('A',randn(6,r)/sqrt(r),'B',randn(n+1,s)/sqrt(s),...
        'C',randn(d,r*s)/sqrt(d),'neighbors',randn(n,7),...
        'n',n,'d',d,'opt',struct('mode','joint'));
    % Include tied cosine distances, duplicate sites, and zero similarities.
    m.neighbors(2,:)=m.neighbors(1,:);m.B(3:5,:)=repmat(m.B(1,:),3,1);
    if s==3,m.C(:,1:r)=0;end
    Q=randn(batch,7);Q(1,:)=m.neighbors(1,:);
    if batch>1,Q(2,:)=0;end
    X=randn(batch,d);
    for fixed=[false true]
        m.fixedWeber=fixed;
        if fixed
            [U,G]=mlpc_weber_geometry(m);m.weberCache=struct('centers',U,'gram',G);
        end
        [a,b]=mlpc_predict(m,X,Q,k);
        z=m;z.fastWeber=true;
        [c,e]=mlpc_predict(z,X,Q,k);
        assert(isequal(b.indices,e.indices)&&isequal(b.similarity,e.similarity));
        assert(max(abs(b.Bquery(:)-e.Bquery(:)))<1e-9 && max(abs(a(:)-c(:)))<1e-9);
        assert(isequal(a>.5,c>.5));
        if batch>1,assert(all(e.Bquery(2,:)==0));end
    end
end
if ~native
    disp('PASS V7 Weber MATLAB fallback. Native backend absent.');
    return
end
% Include a coincident weighted mean where ordinary Weiszfeld divides by zero.
u=mlpc_weber_v7_mex([0;1;-2],[.25 .5 .25],1,1e-12,false);
assert(u==0);
v=mlpc_weber_v7_mex(ones(6,2),[0 0 0;.25 .25 .5],zeros(2),1e-12,true);
assert(isequal(v,[0 0;1 1]));
value=mlpc_weber_v7_mex([0;1],[1 0],1,1e-12,false);assert(value==0);
for entry={{[0;1],[-.5 1],1,1e-12,false},...
           {[0;1],[1 0],NaN,1e-12,false},{[0;1],[1 0],eye(2),1e-12,false},...
           {[0;1],[1 0],1,0,false},{[0;1],[1 0],1,1e-12,1},...
           {sparse([0;1]),[1 0],1,1e-12,false},{[0;1i],[1 0],1,1e-12,false},...
           {[0;1],[1 0 0],1,1e-12,false}}
    args=entry{1};
    rejected=false;
    try
        value=mlpc_weber_v7_mex(args{:}); %#ok<NASGU>
    catch err
        rejected=strcmp(err.identifier,'MLPC:weberV7');
    end
    assert(rejected,'Expected input rejection.');
end
disp('PASS V7 Weber MEX, fixed and adaptive stopping, coincidences and input checks.');
end
