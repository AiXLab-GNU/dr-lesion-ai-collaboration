"""E122 amendment 9 (exploratory, recorded after computation): fair comparison on FGADR test — fine-tuned image AI (3 seeds and mean) vs expert/automatic lesion-feature classifiers vs frozen AI.
Argmax grade for every source; paired image bootstrap (2,000, all five grades present).

Usage: python src/compare_fgadr_finetuned_ai_vs_lesion_features.py | tee artifacts/runs/fgadr_image_ai_finetune_v09/fgadr_finetuned_ai_vs_lesion_features_results_v01.txt   (CPU)
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_image_ai_finetune_v09/.
"""
import numpy as np, pandas as pd, glob
from sklearn.metrics import cohen_kappa_score as K, roc_auc_score as AUC, accuracy_score, confusion_matrix
E='work/e122_fgadr'
f=pd.read_csv(f'{E}/grade_from_lesions_test_probabilities.csv'); y=f.grade.to_numpy()
src={n:f[[f'{n}|p{k}' for k in range(5)]].to_numpy() for n in ['GT (6 lesions, count+area)','v08 auto (6 lesions, count+area)']}
seeds=[]
for p in sorted(glob.glob(f'{E}/image_ai_finetune/predictions_test_seed-*.csv')):
    t=pd.read_csv(p).set_index('image_id').loc[f.image_id]; assert (t.grade.values==y).all()
    P=t[[f'probability_{k}' for k in range(5)]].to_numpy(); seeds.append(P); src[f'Fine-tuned AI seed {p[-12:-4]}']=P
src['Fine-tuned AI (3-seed mean)']=np.mean(seeds,0)
a=pd.read_csv(f'{E}/fgadr_ai_predictions.csv').set_index('image_id').loc[f.image_id]; src['Frozen AI (no FGADR training)']=a[[f'probability_{k}' for k in range(5)]].to_numpy()
def m(P,i=slice(None)):
    yy=y[i]; P=P[i]; return np.array([K(yy,P.argmax(1),weights='quadratic'),accuracy_score(yy,P.argmax(1)),AUC(yy>=2,P[:,2:].sum(1)),AUC(yy>=1,P[:,1:].sum(1))])
print(pd.DataFrame({n:m(P) for n,P in src.items()},index=['QWK','accuracy','referable AUROC','any-DR AUROC']).T.round(3).to_string())
print('note: frozen AI here uses argmax (earlier table used E049 cutpoints)')
FT='Fine-tuned AI (3-seed mean)'; print('Fine-tuned AI confusion (rows true 0..4):\n',confusion_matrix(y,src[FT].argmax(1)))
pairs=[('GT (6 lesions, count+area)',FT),('v08 auto (6 lesions, count+area)',FT),(FT,'Frozen AI (no FGADR training)')]
rng=np.random.default_rng(20261204); B=[]
while len(B)<2000:
    i=rng.integers(0,len(y),len(y))
    if len(set(y[i]))<5: continue
    B.append([m(src[a],i)-m(src[b],i) for a,b in pairs])
B=np.array(B)
for k,(a,b) in enumerate(pairs):
    d=m(src[a])-m(src[b]); lo,hi=np.percentile(B[:,k],[2.5,97.5],axis=0)
    print(f'{a} - {b}: '+' | '.join(f'{n} {d[j]:+.3f} ({lo[j]:+.3f}~{hi[j]:+.3f})' for j,n in enumerate(['QWK','acc','referable AUROC','any-DR AUROC'])))
