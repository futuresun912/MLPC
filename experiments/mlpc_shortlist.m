function c=mlpc_shortlist(name)
%MLPC_SHORTLIST Reuse the same V2 validation candidates for paired controls.
% Columns: map, warm, lambda1, lambda2, cap, local_scale, novelty, lexical, gamma.
% The separate lexical comparison is ineligible for either main result.
switch name
case 'rcv1s2'
    c=[1 4 .01 .01 4 .25 0 0 1];
case 'genbase'
    c=[1 .25 .001 .001 10 .25 0 0 1;1 .05 .01 .1 15 .25 0 0 1;1 .25 .1 .1 20 .25 0 0 1];
    d=c;d(:,7)=1;c=[c;d];
case 'medical'
    c=[1 .25 .001 .001 10 .25 0 0 1;1 1 .01 .1 8 .25 0 0 1;1 2 .01 .1 5 .25 0 0 1;...
       1 .25 .001 .001 10 .25 1 0 1;1 1 .01 .1 8 .25 1 0 1;1 2 .01 .1 5 .25 1 0 1;...
       1 1 .001 .001 4 .10 0 .25 1;1 .75 .001 .001 4 .10 0 .5 1;1 2 .01 .1 5 .25 0 .5 1];
otherwise
    c=[1 100 .001 .001 40 .25 0 0 1;1 250 .1 1 35 .25 0 0 1;...
       1 500 .01 .1 20 .2 0 0 1;1 100 .01 .1 25 .1 0 0 1;...
       2 .1 .001 .001 20 .25 0 0 1;2 .3 .01 .01 30 .25 0 0 1];
    if strcmp(name,'yeast')
        c=[c;3 .2 .001 .001 2 .1 0 0 4;3 .2 .001 .001 6 .1 0 0 2;3 .2 .001 .001 7 .2 0 0 4];
    end
end
end
