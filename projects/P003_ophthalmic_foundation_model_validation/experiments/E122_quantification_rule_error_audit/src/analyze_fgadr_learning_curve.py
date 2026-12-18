"""E122 amendment 9 (exploratory, recorded after computation): learning curve — expert-lesion classifier and fine-tuned image AI with 100/300/600/1,290 training images (same subsets).

Usage: python src/analyze_fgadr_learning_curve.py   (CPU; needs the n_train fine-tuning predictions)
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_image_ai_finetune_v09/.
"""
from pathlib import Path
import numpy as np, pandas as pd, warnings, json; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC
from sklearn.model_selection import train_test_split
E='work/e122_fgadr'
sp=pd.read_csv(f'{E}/measurer_v08_split/fgadr_split.csv'); gt=pd.read_csv(f'{E}/fgadr_gt_features.csv'); d=sp.merge(gt,on='image_id')
LES=['microaneurysm','hemorrhage','hard_exudate','soft_exudate','irma','neovascularization']
cols=[f'gt_{l}_{m}' for l in LES for m in ('count_per_million_fov','area_fraction_fov')]
X=lambda f:np.log1p(f[cols].to_numpy(float)*np.where(np.array(['area' in c for c in cols]),1e4,1))
tr0,va,te=[d[d.split==s].reset_index(drop=True) for s in ('train','validation','test')]
cand=[('LR',dict(C=c)) for c in (0.01,0.1,1,10)]+[('HGB',dict(learning_rate=lr,max_depth=md)) for lr in (0.03,0.1) for md in (2,3,None)]
mk=lambda n,p: make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,**p)) if n=='LR' else HistGradientBoostingClassifier(max_iter=300,random_state=0,**p)
def met(y,P): return dict(qwk=K(y,P.argmax(1),weights='quadratic'),ref_auroc=AUC(y>=2,P[:,2:].sum(1)),anydr_auroc=AUC(y>=1,P[:,1:].sum(1)))
out={}
for n in (100,300,600,1290):
    tr=tr0 if n==1290 else train_test_split(tr0,train_size=n,stratify=tr0.grade,random_state=20261204)[0]
    best=max(cand,key=lambda c:K(va.grade,mk(*c).fit(X(tr),tr.grade).predict(X(va)),weights='quadratic'))
    les=met(te.grade.to_numpy(),mk(*best).fit(X(tr),tr.grade).predict_proba(X(te)))
    tag=f'n{n}_seed-20261204' if n<1290 else 'seed-20261204'
    a=pd.read_csv(f'{E}/image_ai_finetune/predictions_test_{tag}.csv').set_index('image_id').loc[te.image_id]
    ai=met(te.grade.to_numpy(),a[[f'probability_{k}' for k in range(5)]].to_numpy())
    out[n]={'lesion_model':les,'image_ai':ai,'lesion_model_choice':f'{best[0]} {best[1]}'}
fr=pd.read_csv(f'{E}/fgadr_ai_predictions.csv').set_index('image_id').loc[te.image_id]
out[0]={'image_ai':met(te.grade.to_numpy(),fr[[f'probability_{k}' for k in range(5)]].to_numpy())}
print(json.dumps(out,indent=1)); json.dump(out,open(Path(__file__).resolve().parents[1]/'artifacts/runs/fgadr_image_ai_finetune_v09/fgadr_learning_curve_v01.json','w'),indent=1)
