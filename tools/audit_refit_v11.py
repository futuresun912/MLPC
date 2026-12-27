"""Check deployment refits separately from the original test protocol."""
from pathlib import Path
from itertools import product
import argparse
if __package__:
    from . import audit_extensions_v10 as ext
else:
    import audit_extensions_v10 as ext
a=ext.a
ROOT=a.ROOT
BLOCKS=('v10','v11')


def summarize(folder):
    refs={r['dataset']:r for r in a.load(ROOT/'protocol/table_iii.csv')}
    old={};new={}
    for b in BLOCKS:
        base=folder if b=='v11' else ROOT/'results'/b
        strict=ext.main.index(base/'fits.csv',a.DATA,[b],[None])
        dev=ext.index(a.load(base/'development_fits.csv'),['dataset','split'],
                      product(a.DATA,map(str,ext.SPLITS)))
        for ds,j in product(a.DATA,ext.SPLITS):
            r=dev[ds,str(j)]
            a.check(all(minimum-a.EPS<=float(r[k])<=1 for k,minimum in zip('ABC',[.75,2/3,.75])),
                    'development budgets')
            old[b,ds,j]=strict[ds,b,j,None]
            new[b,ds,j]=r
    summary=[]
    for label,blocks in [('v11',('v11',)),('all10',BLOCKS)]:
        for ds in a.DATA:
            keys=list(product(blocks,[ds],ext.SPLITS))
            summary.extend(ext.compare(label,ds,[old[k] for k in keys],[new[k] for k in keys],refs))
        for auc in ('auc','auc_label'):
            scores=[r for r in summary if r['study']==label and r['metric'] in ('acc',auc,'macro','micro')]
            print(label,auc,sum(r['passed'] for r in scores),'of 24 means',
                  sum(r['split_passes'] for r in scores),'of',sum(r['splits'] for r in scores),
                  [(r['dataset'],r['metric'],r['mean']) for r in scores if not r['passed']])
    a.save(folder/'development_summary.csv',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=ROOT/'results/v11')
    p.add_argument('--summary-only',action='store_true')
    args=p.parse_args()
    if not args.summary_only:
        ext.collect_development(args.directory,'v11')
    summarize(args.directory)
