"""E122 amendment 9 (exploratory, recorded after computation): one FGADR test image per grade with expert masks beside the amendment-8 (v08) predicted masks.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python src/draw_fgadr_lesion_mask_v08_comparison.py artifacts/runs/fgadr_lesion_mask_examples_v09/fgadr_test_lesion_mask_v08_comparison_v01.png   [GPU]
The figure contains FGADR pixels: it stays in the gitignored run folder and must not be committed, published or put in decks.
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_lesion_mask_examples_v09/.
"""
import sys, os, json, numpy as np, pandas as pd, torch
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_dilation
SRC = Path('projects/P003_ophthalmic_foundation_model_validation/experiments/E122_quantification_rule_error_audit/src')
sys.path.insert(0, str(SRC)); import infer_brset_ai_and_lesions as V2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.is_available()
R = 'resources/datasets/public_dr/fgadr/seg_set'
M = Path('work/e122_fgadr/measurer_v08')
L = [('microaneurysm','Microaneurysms_Masks','Microaneurysm',(255,255,0)),('hemorrhage','Hemohedge_Masks','Hemorrhage',(255,0,0)),
     ('hard_exudate','HardExudate_Masks','Hard exudate',(0,255,255)),('soft_exudate','SoftExudate_Masks','Soft exudate',(255,0,255)),
     ('irma','IRMA_Masks','IRMA',(0,255,0)),('neovascularization','Neovascularization_Masks','Neovascularization',(255,140,0))]
pick = [('1699_1.png',0),('1162_1.png',1),('1247_1.png',2),('1698_3.png',3),('1249_1.png',4)]
man = pd.DataFrame({'image_id':[p for p,_ in pick], 'image_path':[f'{R}/Original_Images/{p}' for p,_ in pick]})
dev = torch.device('cuda'); segs = {}
for t,*_ in L:
    segs[t] = []
    for s in (20261202, 20261203):
        thr = json.loads((M/t/f'validation_seed-{s}.json').read_text())['threshold']
        m = V2.Vgg16HedStyleSegmenter().to(dev); m.load_state_dict(torch.load(M/t/f'model_seed-{s}.pt', map_location='cpu', weights_only=True)['model_state_dict']); m.eval()
        segs[t].append((m, float(thr)))
ds = V2.BrsetDataset(man); pred = {}
with torch.inference_mode():
    for i in range(len(ds)):
        _, seg, iid = ds[i]; seg = seg[None].to(dev).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred[iid] = {t: [(torch.sigmoid(m(seg)[:,0].float()) >= thr)[0].cpu().numpy() for m,thr in ms] for t,ms in segs.items()}
def overlay(im, masks):
    ov = im.astype(float).copy(); names = []
    for (t,_,n,col) in L:
        m = masks.get(t)
        if m is None or not m.any(): continue
        m2 = binary_dilation(m, iterations=3); ov[m2] = 0.25*ov[m2] + 0.75*np.array(col); names.append(n)
    return ov.astype(np.uint8), names
def cap(names): return '\n'.join(', '.join(names[k:k+2]) for k in range(0,len(names),2)) or 'no lesion'
fig, ax = plt.subplots(3, 5, figsize=(25, 17), gridspec_kw={'hspace':0.2})
for j,(iid,g) in enumerate(pick):
    im = np.asarray(Image.open(f'{R}/Original_Images/{iid}').convert('RGB')); h,w = im.shape[:2]; fov = V2.retinal_fov(im)
    gt = {t: (np.asarray(Image.open(f'{R}/{d}/{iid}').convert('L'))>127) for t,d,_,_ in L if os.path.exists(f'{R}/{d}/{iid}')}
    pr = {}
    for t,ps in pred[iid].items():
        up = [(np.asarray(Image.fromarray(p.astype(np.uint8)*255).resize((w,h), Image.Resampling.NEAREST))>0) & fov for p in ps]
        pr[t] = up[0] & up[1]
    o1,n1 = overlay(im, gt); o2,n2 = overlay(im, pr)
    ax[0,j].imshow(im); ax[0,j].set_title(f'{iid} · ICDR grade {g}', fontsize=15)
    ax[1,j].imshow(o1); ax[1,j].set_title('Expert: '+cap(n1), fontsize=12)
    ax[2,j].imshow(o2); ax[2,j].set_title('v08: '+cap(n2), fontsize=12)
    for a in ax[:,j]: a.axis('off')
for r,lab in enumerate(['Original','Expert mask','v08 prediction']):
    fig.text(0.005, 0.80-r*0.285, lab, rotation=90, fontsize=16, va='center')
fig.legend(handles=[Patch(color=np.array(c)/255,label=n) for *_,n,c in L], loc='lower center', ncol=6, fontsize=14, frameon=False)
fig.suptitle('FGADR test images: expert lesion masks vs FGADR-trained measurer v08 (both seeds agree; dilated for visibility)', fontsize=17)
out = sys.argv[1]; plt.savefig(out, dpi=70, bbox_inches='tight')
print(json.dumps({'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'gpu': torch.cuda.get_device_name(0), 'out': out}))
