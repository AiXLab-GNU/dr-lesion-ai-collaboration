"""E122 amendment 9 (exploratory, recorded after computation): one table of every FGADR test grading method (QWK, accuracy, referable sensitivity/specificity/AUROC, any-DR AUROC)
and single-lesion AUROC/Spearman for the expert counts.

Usage: python src/summarize_fgadr_grading_methods.py | tee artifacts/runs/fgadr_ai_lesion_agreement_v09/fgadr_grading_method_summary_v01.txt   (CPU)
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_ai_lesion_agreement_v09/.
"""
import numpy as np, pandas as pd, glob
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
E='work/e122_fgadr'
T=pd.read_csv(f'{E}/grade_from_lesions_test_probabilities.csv'); V=pd.read_csv(f'{E}/grade_from_lesions_validation_probabilities.csv'); y=T.grade.to_numpy(); yv=V.grade.to_numpy()
g=lambda f,n:f[[f'{n}|p{k}' for k in range(5)]].to_numpy()
ai=lambda s,ids:np.mean([pd.read_csv(p).set_index('image_id').loc[ids][[f'probability_{k}' for k in range(5)]].to_numpy() for p in sorted(glob.glob(f'{E}/image_ai_finetune/predictions_{s}_seed-*.csv'))],0)
A,Av=ai('test',T.image_id),ai('validation',V.image_id)
fr=pd.read_csv(f'{E}/fgadr_ai_predictions.csv').set_index('image_id').loc[T.image_id][[f'probability_{k}' for k in range(5)]].to_numpy()
G6,G4,V8,V3=[g(T,n) for n in ['GT (6 lesions, count+area)','GT (4 lesions, count only)','v08 auto (6 lesions, count+area)','v03 auto (4 lesions, count only)']]
G6v,V8v=g(V,'GT (6 lesions, count+area)'),g(V,'v08 auto (6 lesions, count+area)')
def stack(Fv,Ft):
    Xv,Xt=np.log(np.c_[Fv,Av]+1e-4),np.log(np.c_[Ft,A]+1e-4); return LogisticRegression(C=0.1,max_iter=5000).fit(Xv,yv).predict_proba(Xt)
M={'frozen AI':fr,'FT AI':A,'expert6':G6,'expert4':G4,'auto v08':V8,'auto v03':V3,'auto v08 + AI avg':(V8+A)/2,'expert + AI avg':(G6+A)/2,'expert + AI stack':stack(G6v,G6)}
rows=[]
for n,P in M.items():
    pg=P.argmax(1); r=pg>=2; yt=y>=2
    rows.append([n,K(y,pg,weights='quadratic'),accuracy_score(y,pg),r[yt].mean(),(~r)[~yt].mean(),AUC(yt,P[:,2:].sum(1)),AUC(y>=1,P[:,1:].sum(1))])
print(pd.DataFrame(rows,columns=['method','QWK','acc','ref sens','ref spec','ref AUROC','anyDR AUROC']).round(3).to_string())
gt=pd.read_csv(f'{E}/fgadr_gt_features.csv').set_index('image_id').loc[T.image_id]
for l in ['microaneurysm','hemorrhage','hard_exudate','soft_exudate','irma','neovascularization']:
    x=gt[f'gt_{l}_count_per_million_fov']; print(l,'ref AUROC',round(AUC(y>=2,x),3),'anyDR AUROC',round(AUC(y>=1,x),3),'grade spearman',round(pd.Series(x.values).corr(pd.Series(y),method='spearman'),3))
