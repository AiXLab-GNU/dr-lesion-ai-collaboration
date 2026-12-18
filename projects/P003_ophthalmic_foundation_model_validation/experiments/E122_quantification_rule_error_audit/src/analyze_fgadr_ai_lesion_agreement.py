"""E122 amendment 9 (exploratory, recorded after computation): where the fine-tuned AI and the expert-lesion classifier agree/disagree on FGADR test, which calls the equal average
changes (corrected/broken by grade, lesion profile, move), and referable sensitivity/specificity.

Usage: python src/analyze_fgadr_ai_lesion_agreement.py | tee artifacts/runs/fgadr_ai_lesion_agreement_v09/fgadr_ai_lesion_agreement_results_v01.txt   (CPU)
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_ai_lesion_agreement_v09/.
"""
import numpy as np, pandas as pd, glob, json
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC
E='work/e122_fgadr'
LES=['microaneurysm','hemorrhage','hard_exudate','soft_exudate','irma','neovascularization']
gt=pd.read_csv(f'{E}/fgadr_gt_features.csv'); sp=pd.read_csv(f'{E}/measurer_v08_split/fgadr_split.csv')
d=sp.merge(gt,on='image_id')
pres=pd.DataFrame({l:(d[f'gt_{l}_count_per_million_fov']>0).groupby(d.grade).mean()*100 for l in LES}).round(0)
print('expert lesion presence % by grade (all 1842):\n',pres, '\nn by grade', d.grade.value_counts().sort_index().tolist())
print('split counts', sp.split.value_counts().to_dict())
T=pd.read_csv(f'{E}/grade_from_lesions_test_probabilities.csv'); y=T.grade.to_numpy()
L=T[[f'GT (6 lesions, count+area)|p{k}' for k in range(5)]].to_numpy()
A=np.mean([pd.read_csv(p).set_index('image_id').loc[T.image_id][[f'probability_{k}' for k in range(5)]].to_numpy() for p in sorted(glob.glob(f'{E}/image_ai_finetune/predictions_test_seed-*.csv'))],0)
C=(A+L)/2; a,l,c=A.argmax(1),L.argmax(1),C.argmax(1)
agree=a==l; print('agree',agree.mean().round(3),agree.sum(),'disagree',(~agree).sum())
for nm,m in [('agree',agree),('disagree',~agree),('all',np.ones(len(y),bool))]:
    print(nm, 'AI',(a==y)[m].mean().round(3),'lesions',(l==y)[m].mean().round(3),'combined',(c==y)[m].mean().round(3),'n',m.sum())
# disagreement types
for nm,m in [('AI higher grade',a>l),('lesions higher grade',l>a)]:
    print(nm,m.sum(),'AI',(a==y)[m].mean().round(3),'les',(l==y)[m].mean().round(3),'comb',(c==y)[m].mean().round(3),'comb sides with AI',(c==a)[m].mean().round(2),'with les',(c==l)[m].mean().round(2))
ch=c!=a; corr=ch&(c==y)&(a!=y); brk=ch&(c!=y)&(a==y); both=ch&(c!=y)&(a!=y)
print('changed',ch.sum(),'corrected',corr.sum(),'broken',brk.sum(),'changed both wrong',both.sum(),'still wrong unchanged',((~ch)&(a!=y)).sum())
tg=pd.DataFrame({'grade':y,'corr':corr,'brk':brk,'both':both,'AIwrong':a!=y,'combwrong':c!=y})
print(tg.groupby('grade').sum())
# lesion profile of test images
t=gt.set_index('image_id').loc[T.image_id]
P={l:(t[f'gt_{l}_count_per_million_fov']>0).to_numpy() for l in LES}
prof=np.where(~np.any([P[x] for x in LES],0),'none',np.where(P['irma']|P['neovascularization'],'IRMA/NV',np.where(P['hemorrhage']|P['hard_exudate']|P['soft_exudate'],'H/EX/CWS','MA only')))
tp=pd.DataFrame({'profile':prof,'corr':corr,'brk':brk,'n':1,'AIright':a==y,'combright':c==y})
print(tp.groupby('profile').sum())
# direction of corrections
print('corrected moves (AI->comb):',pd.Series([f'{a[i]}->{c[i]} (true {y[i]})' for i in np.where(corr)[0]]).value_counts().to_dict())
print('broken moves:',pd.Series([f'{a[i]}->{c[i]} (true {y[i]})' for i in np.where(brk)[0]]).value_counts().to_dict())
# referable binary
for nm,P_ in [('AI',A),('lesions',L),('comb',C)]:
    pr=P_.argmax(1)>=2; yt=y>=2
    print(nm,'referable sens',pr[yt].mean().round(3),'spec',(~pr)[~yt].mean().round(3),'acc',(pr==yt).mean().round(3))
# AI error correction and disagreement flag: expert (GT6) vs automatic (v08) lesions, equal average
print('--- AI error correction, expert vs automatic lesions ---')
aw=a!=y
for n in ['GT (6 lesions, count+area)','v08 auto (6 lesions, count+area)']:
    Ln=T[[f'{n}|p{k}' for k in range(5)]].to_numpy(); ln=Ln.argmax(1); cn=((A+Ln)/2).argmax(1)
    fix=aw&(cn==y); brk=(~aw)&(cn!=y); dis=a!=ln
    print(n,'| AI wrong',aw.sum(),'fixed',fix.sum(),'broken',brk.sum(),'combined wrong',(cn!=y).sum(),
          '| disagree',dis.sum(),'AI errors in disagreement',(aw&dis).sum(),'AI acc agree %.3f disagree %.3f'%((a==y)[~dis].mean(),(a==y)[dis].mean()))
    for g in range(5):
        m=y==g; print('  grade',g,'AI wrong',aw[m].sum(),'fixed',fix[m].sum(),'broken',brk[m].sum())
