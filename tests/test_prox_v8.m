function test_prox_v8()
%TEST_PROX_V8 Compare both implementations with the exact KKT conditions.
old=rng;guard=onCleanup(@()rng(old)); %#ok<NASGU>
rng(812,'twister');
o=struct('penalty','exclusive','p',2,'q',2,'fastProx',false);q=o;q.fastProx=true;
for n=[1 31 32 33 97]
    for d=[1 10 202]
        V=randn(n,d);V(abs(V)<.5)=0;
        for scale={.005,4,linspace(0,1,n)'}
            a=scale{1};
            U=mlpc_prox(V,[],a,o);W=mlpc_prox(V,[],a,q);
            assert(norm(U-W,'fro')<1e-11*max(1,norm(U,'fro')));
            weight=2*a.*sum(abs(W),2);
            B=sign(V).*max(0,bsxfun(@minus,abs(V),weight));
            assert(norm(W-B,'fro')<1e-10*max(1,norm(W,'fro')));
        end
    end
end
if exist('mlpc_prox_v8_mex','file')==3
    for param={-1,inf,NaN,[1 2],sparse(1)}
        bad=false;
        try
            U=mlpc_prox_v8_mex(ones(2),param{1}); %#ok<NASGU>
        catch
            bad=true;
        end
        assert(bad);
    end
    assert(isequal(mlpc_prox_v8_mex([2 -1 1],.5),[1 0 0]));
    disp('PASS V8 native proximal map, tiled edge cases, KKT and bad inputs.');
else
    disp('PASS V8 MATLAB proximal fallback and KKT. Native backend absent.');
end
end
