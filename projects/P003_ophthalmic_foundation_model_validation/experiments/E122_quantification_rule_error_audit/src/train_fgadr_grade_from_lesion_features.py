"""E122 amendment 9 (exploratory, recorded after computation): DR grade (ICDR 0-4) from lesion features only — expert masks (6 lesions count+area; 4 lesions count), automatic v08 and v03.
Model per source chosen by FGADR validation QWK (LR C grid, HGB lr x depth grid); test (277) evaluated once; grouped 5-fold CV as secondary.

Usage: python src/train_fgadr_grade_from_lesion_features.py | tee artifacts/runs/fgadr_grade_from_lesion_features_v09/fgadr_grade_from_lesion_features_results_v01.txt
Writes grade_from_lesions_{test,validation}_probabilities.csv (row level) for the comparison and combination scripts. CPU.
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_grade_from_lesion_features_v09/.
"""
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
E='work/e122_fgadr'
sp=pd.read_csv(f'{E}/measurer_v08_split/fgadr_split.csv')[['image_id','grade','group','split']]
gt=pd.read_csv(f'{E}/fgadr_gt_features.csv'); v8=pd.read_csv(f'{E}/fgadr_measurer_v08_features.csv'); v3=pd.read_csv(f'{E}/fgadr_auto_v03_features.csv')
ai=pd.read_csv(f'{E}/fgadr_ai_predictions.csv')
LES=['microaneurysm','hemorrhage','hard_exudate','soft_exudate','irma','neovascularization']
d=sp.merge(gt,on='image_id').merge(v8.add_prefix('v8_').rename(columns={'v8_image_id':'image_id'}),on='image_id').merge(v3.add_prefix('v3_').rename(columns={'v3_image_id':'image_id'}),on='image_id').merge(ai,on='image_id')
S={'GT (6 lesions, count+area)':[f'gt_{l}_{m}' for l in LES for m in ('count_per_million_fov','area_fraction_fov')],
   'GT (4 lesions, count only)':[f'gt_{l}_count_per_million_fov' for l in LES[:4]],
   'v08 auto (6 lesions, count+area)':[f'v8_{l}_{m}' for l in LES for m in ('count_per_million_fov','area_fraction_fov')],
   'v03 auto (4 lesions, count only)':[f'v3_{l}_count_per_million_fov' for l in ['microaneurysm','hemorrhage','hard_exudate','cotton_wool_spot']]}
def X(cols,idx): return np.log1p(d.loc[idx,cols].to_numpy(float)*np.where(np.array(['area' in c for c in cols]),1e4,1))
cand=[('LR',dict(C=c)) for c in (0.01,0.1,1,10)]+[('HGB',dict(learning_rate=lr,max_depth=md)) for lr in (0.03,0.1) for md in (2,3,None)]
def mk(n,p): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,**p)) if n=='LR' else HistGradientBoostingClassifier(max_iter=300,random_state=0,**p)
tr,va,te=[d.index[d.split==s] for s in ('train','validation','test')]; y=d.grade.to_numpy()
def metrics(yt,P):
    pg=P.argmax(1); return {'qwk':K(yt,pg,weights='quadratic'),'acc':accuracy_score(yt,pg),'referable_auroc':AUC(yt>=2,P[:,2:].sum(1)),'anydr_auroc':AUC(yt>=1,P[:,1:].sum(1))}
res={}; probs={}; vprobs={}
for name,cols in S.items():
    best=max(cand,key=lambda c:K(y[va],mk(*c).fit(X(cols,tr),y[tr]).predict(X(cols,va)),weights='quadratic'))
    m=mk(*best).fit(X(cols,tr),y[tr]); P=m.predict_proba(X(cols,te)); probs[name]=P; vprobs[name]=m.predict_proba(X(cols,va))
    res[name]={'model':f'{best[0]} {best[1]}',**metrics(y[te],P)}
    # secondary: grouped 5-fold CV over all 1,842 with the selected model
    oof=np.zeros((len(d),5))
    for a,b in StratifiedGroupKFold(5,shuffle=True,random_state=20261204).split(d,y,d.group): oof[b]=mk(*best).fit(X(cols,d.index[a]),y[a]).predict_proba(X(cols,d.index[b]))
    res[name]['cv_all_qwk']=K(y,oof.argmax(1),weights='quadratic'); res[name]['cv_all_acc']=accuracy_score(y,oof.argmax(1))
    if name.startswith('GT (6'): cm=confusion_matrix(y[te],P.argmax(1))
t=d.loc[te]
res['Image AI (frozen E049)']={'model':'image','qwk':K(t.grade,t.predicted_grade,weights='quadratic'),'acc':accuracy_score(t.grade,t.predicted_grade),
  'referable_auroc':AUC(t.grade>=2,t.expected_grade),'anydr_auroc':AUC(t.grade>=1,t.expected_grade),
  'cv_all_qwk':K(d.grade,d.predicted_grade,weights='quadratic'),'cv_all_acc':accuracy_score(d.grade,d.predicted_grade)}
print(pd.DataFrame(res).T.round(3).to_string())
print('GT6 test confusion (rows=true 0..4, cols=pred):\n',cm)
# paired bootstrap on test: GT6 - AI, GT6 - v08, GT6 - GT4
rng=np.random.default_rng(20261204); yt=y[te]; aip=t.predicted_grade.to_numpy(); aie=t.expected_grade.to_numpy()
def stat(idx,src):
    if src=='AI': return K(yt[idx],aip[idx],weights='quadratic'),AUC(yt[idx]>=2,aie[idx])
    P=probs[src][idx]; return K(yt[idx],P.argmax(1),weights='quadratic'),AUC(yt[idx]>=2,P[:,2:].sum(1))
pairs=[('GT (6 lesions, count+area)','AI'),('GT (6 lesions, count+area)','v08 auto (6 lesions, count+area)'),('GT (4 lesions, count only)','v03 auto (4 lesions, count only)'),('GT (6 lesions, count+area)','GT (4 lesions, count only)'),('v08 auto (6 lesions, count+area)','AI')]
B=[]
for _ in range(2000):
    i=rng.integers(0,len(yt),len(yt))
    if len(set(yt[i]))<5: continue
    B.append([np.subtract(stat(i,a),stat(i,b)) for a,b in pairs])
B=np.array(B)
for k,(a,b) in enumerate(pairs):
    q=np.percentile(B[:,k,0],[2.5,97.5]); r=np.percentile(B[:,k,1],[2.5,97.5]); pa,pb=stat(np.arange(len(yt)),a),stat(np.arange(len(yt)),b)
    print(f'{a} - {b}: QWK {pa[0]-pb[0]:+.3f} ({q[0]:+.3f}~{q[1]:+.3f}) | referable AUROC {pa[1]-pb[1]:+.3f} ({r[0]:+.3f}~{r[1]:+.3f})')
# test-set probabilities for the fine-tuned image AI comparison (row level, stays in /tmp)
pd.concat([pd.DataFrame(P,columns=[f'{n}|p{k}' for k in range(5)]) for n,P in probs.items()],axis=1).assign(image_id=d.loc[te,'image_id'].values,grade=y[te]).to_csv(f'{E}/grade_from_lesions_test_probabilities.csv',index=False)
pd.concat([pd.DataFrame(P,columns=[f'{n}|p{k}' for k in range(5)]) for n,P in vprobs.items()],axis=1).assign(image_id=d.loc[va,'image_id'].values,grade=y[va]).to_csv(f'{E}/grade_from_lesions_validation_probabilities.csv',index=False)
