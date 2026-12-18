"""E122 amendment 9 (exploratory, recorded after computation): combine the FGADR-fine-tuned image AI (3-seed mean) with lesion-feature classifiers.
Equal probability average; weighted average and stacked LR chosen/fitted on FGADR validation (275) only; test (277) once.

Usage: python src/combine_fgadr_ai_and_lesion_features.py | tee artifacts/runs/fgadr_ai_lesion_combination_v09/fgadr_ai_lesion_combination_results_v01.txt   (CPU)
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_ai_lesion_combination_v09/.
"""
import numpy as np, pandas as pd, glob, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
E='work/e122_fgadr'
def ai(split, ids):
    ps=[pd.read_csv(p).set_index('image_id').loc[ids][[f'probability_{k}' for k in range(5)]].to_numpy() for p in sorted(glob.glob(f'{E}/image_ai_finetune/predictions_{split}_seed-*.csv'))]
    assert len(ps)==3; return np.mean(ps,0)
V=pd.read_csv(f'{E}/grade_from_lesions_validation_probabilities.csv'); T=pd.read_csv(f'{E}/grade_from_lesions_test_probabilities.csv')
yv,yt=V.grade.to_numpy(),T.grade.to_numpy()
FEAT={'Expert lesion masks':'GT (6 lesions, count+area)','Automatic lesions (v08)':'v08 auto (6 lesions, count+area)'}
get=lambda f,n:f[[f'{n}|p{k}' for k in range(5)]].to_numpy()
Av,At=ai('validation',V.image_id),ai('test',T.image_id)
q=lambda y,P:K(y,P.argmax(1),weights='quadratic')
def m(y,P,i=slice(None)):
    y=y[i];P=P[i]; return np.array([K(y,P.argmax(1),weights='quadratic'),accuracy_score(y,P.argmax(1)),AUC(y>=2,P[:,2:].sum(1)),AUC(y>=1,P[:,1:].sum(1))])
src={'Fine-tuned image AI':At}; info={}
for lab,n in FEAT.items():
    Fv,Ft=get(V,n),get(T,n); src[lab]=Ft
    src[f'{lab} + AI: equal average']=(Ft+At)/2
    w=max(np.arange(0,1.001,0.05),key=lambda w:(q(yv,w*Fv+(1-w)*Av),-abs(w-0.5))); info[lab]=f'weight on lesions {w:.2f}'
    src[f'{lab} + AI: weighted average (w from val)']=w*Ft+(1-w)*At
    Xv,Xt=np.log(np.c_[Fv,Av]+1e-4),np.log(np.c_[Ft,At]+1e-4); cv=StratifiedKFold(5,shuffle=True,random_state=0)
    C=max([0.01,0.1,1,10],key=lambda c:q(yv,cross_val_predict(LogisticRegression(C=c,max_iter=5000),Xv,yv,cv=cv,method='predict_proba')))
    src[f'{lab} + AI: stacked LR (fit on val, C={C})']=LogisticRegression(C=C,max_iter=5000).fit(Xv,yv).predict_proba(Xt)
print('validation-chosen weights:',info)
tab=pd.DataFrame({n:m(yt,P) for n,P in src.items()},index=['QWK','accuracy','referable AUROC','any-DR AUROC']).T
tab['correct by grade 0/1/2/3/4']=[ '/'.join(str(int(((P.argmax(1)==yt)&(yt==g)).sum())) for g in range(5)) for P in src.values()]
print('test n per grade:',np.bincount(yt)); print(tab.round(3).to_string())
pairs=[('Expert lesion masks + AI: weighted average (w from val)','Fine-tuned image AI'),('Expert lesion masks + AI: weighted average (w from val)','Expert lesion masks'),
       ('Expert lesion masks + AI: equal average','Fine-tuned image AI'),('Expert lesion masks + AI: equal average','Expert lesion masks'),
       ('Automatic lesions (v08) + AI: weighted average (w from val)','Fine-tuned image AI'),('Automatic lesions (v08) + AI: equal average','Fine-tuned image AI')]
rng=np.random.default_rng(20261204); B=[]
while len(B)<2000:
    i=rng.integers(0,len(yt),len(yt))
    if len(set(yt[i]))<5: continue
    B.append([m(yt,src[a],i)-m(yt,src[b],i) for a,b in pairs])
B=np.array(B)
for k,(a,b) in enumerate(pairs):
    d=m(yt,src[a])-m(yt,src[b]); lo,hi=np.percentile(B[:,k],[2.5,97.5],axis=0)
    print(f'{a}  vs  {b}: '+' | '.join(f'{n} {d[j]:+.3f} ({lo[j]:+.3f}~{hi[j]:+.3f})' for j,n in enumerate(['QWK','acc','ref AUROC','anyDR AUROC'])))
