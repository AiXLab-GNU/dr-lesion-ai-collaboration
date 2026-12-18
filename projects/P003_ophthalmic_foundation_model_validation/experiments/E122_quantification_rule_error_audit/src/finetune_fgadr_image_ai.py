"""E122 amendment 9 (exploratory, recorded after computation): fine-tune the E049 universal grader on the FGADR training split (same split as the lesion-feature classifiers).
Recipe = E049 locked development recipe (hybrid loss, LRs, max 20 epochs, patience 5, batch 24 x accum 2, input 384, flip TTA),
grade-balanced sampler; epoch chosen by FGADR validation QWK; test evaluated once. Optional training subset (learning curve):
grade-stratified train_test_split(random_state=20261204).

Usage: CUDA_VISIBLE_DEVICES=<gpu> python src/finetune_fgadr_image_ai.py <seed> [n_train] [draw_seed]   [GPU required, no CPU fallback]
Seeds 20261204-20261206 on the full 1,290 images; seed 20261204 with n_train 100, 300, 600.
Amendment 13 (data efficiency): draw_seed 20261209-20261218 for n_train 25-600; outputs tagged n<N>_draw-<draw_seed>_seed-<seed>,
summary JSON in artifacts/runs/fgadr_data_efficiency_v13/. FGADR-derived weights stay in /tmp.
Row-level inputs/outputs stay in work/e122_fgadr/
(FGADR: non-commercial research use, no redistribution). Summary output: artifacts/runs/fgadr_image_ai_finetune_v09/.
"""
import sys, os, json, time, numpy as np, pandas as pd, torch
from pathlib import Path
from torch.utils.data import DataLoader, WeightedRandomSampler
P = Path('projects/P003_ophthalmic_foundation_model_validation')
sys.path.insert(0, str(P / 'studies/diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/src'))
import sota_accuracy_first_grading as E
from sklearn.metrics import cohen_kappa_score
assert os.environ.get('CUDA_VISIBLE_DEVICES') and torch.cuda.is_available(), 'CUDA required; no CPU fallback'
seed = int(sys.argv[1]); NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 0; DRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 0; E.seed_everything(seed); dev = torch.device('cuda')
ROW = Path('work/e122_fgadr'); OUT = ROW / 'image_ai_finetune'
RUN = Path(__file__).resolve().parents[1] / 'artifacts/runs' / ('fgadr_data_efficiency_v13' if DRAW else 'fgadr_image_ai_finetune_v09'); RUN.mkdir(parents=True, exist_ok=True)
sp = pd.read_csv(ROW / 'measurer_v08_split/fgadr_split.csv').rename(columns={'image_id': 'sample_id'})
tr, va, te = [sp[sp.split == s].reset_index(drop=True) for s in ('train', 'validation', 'test')]
if NTR:
    from sklearn.model_selection import train_test_split
    tr = train_test_split(tr, train_size=NTR, stratify=tr.grade, random_state=DRAW or 20261204)[0].reset_index(drop=True)
TAG = (f'n{NTR}_draw-{DRAW}_seed-{seed}' if DRAW else f'n{NTR}_seed-{seed}') if NTR else f'seed-{seed}'
C = E.CONFIG['development']; bs, acc = int(C['batch_size']), int(C['accumulation_steps'])
src = P / 'studies/diabetic_retinopathy/experiments/E049_sota_accuracy_first_dr_grading/artifacts/runs/sota_accuracy_first_dr_grading_v01'
ck = src / 'selected_model_universal.pt'; lock = json.loads((src / 'development_lock_universal.json').read_text())
assert E.sha256_file(ck) == lock['checkpoint_sha256']
model = E.DRGrader(); model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True)['state_dict'], strict=True); model.to(dev)
def loader(f, train, s):
    sampler = None
    if train:
        w = 1.0 / f.grade.map(f.grade.value_counts()).to_numpy(float)
        sampler = WeightedRandomSampler(torch.as_tensor(w / w.mean()), len(f), replacement=True, generator=torch.Generator().manual_seed(s))
    return DataLoader(E.GradeDataset(f, train), batch_size=bs, sampler=sampler, shuffle=False, num_workers=8, pin_memory=True)
@torch.inference_mode()
def infer(f):
    model.eval(); out = []
    for x, _, ids in loader(f, False, seed):
        x = x.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = (model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        out.append(p.float().cpu().numpy())
    return np.concatenate(out)
opt = torch.optim.AdamW([{'params': model.features.parameters(), 'lr': float(C['backbone_lr'])},
                         {'params': list(model.avg_pool.parameters()) + list(model.classifier.parameters()), 'lr': float(C['classifier_lr'])}], weight_decay=float(C['weight_decay']))
epochs = int(C['max_epochs']); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
P0 = infer(va); best = (cohen_kappa_score(va.grade, P0.argmax(1), weights='quadratic'), 0); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
hist = [{'epoch': 0, 'val_qwk': best[0]}]; remain = int(C['early_stopping_patience']); t0 = time.time()
for ep in range(1, epochs + 1):
    model.train(); opt.zero_grad(set_to_none=True); L = loader(tr, True, seed * 100 + ep)
    for st, (x, y, _) in enumerate(L, 1):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, _ = E.hybrid_loss(model(x), y)
        (loss / acc).backward()
        if st % acc == 0 or st == len(L):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); opt.zero_grad(set_to_none=True)
    sch.step(); q = cohen_kappa_score(va.grade, infer(va).argmax(1), weights='quadratic'); hist.append({'epoch': ep, 'val_qwk': q}); print(json.dumps(hist[-1]), flush=True)
    if q > best[0]: best = (q, ep); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; remain = int(C['early_stopping_patience'])
    else:
        remain -= 1
        if remain <= 0: break
model.load_state_dict(best_state); torch.save({'state_dict': best_state, 'seed': seed, 'best_epoch': best[1]}, OUT / f'model_{TAG}.pt')
for name, f in (('validation', va), ('test', te)):
    pr = infer(f); pd.DataFrame(pr, columns=[f'probability_{k}' for k in range(5)]).assign(image_id=f.sample_id.values, grade=f.grade.values).to_csv(OUT / f'predictions_{name}_{TAG}.csv', index=False)
meta = {'seed': seed, 'best_epoch': best[1], 'best_val_qwk': best[0], 'history': hist, 'seconds': round(time.time() - t0), 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
        'gpu': torch.cuda.get_device_name(0), 'init_checkpoint_sha256': lock['checkpoint_sha256'], 'train': len(tr), 'validation': len(va), 'test': len(te), 'draw_seed': DRAW or None}
(RUN / f'finetune_{TAG}.json').write_text(json.dumps(meta, indent=1)); print(json.dumps({k: meta[k] for k in ('seed', 'best_epoch', 'best_val_qwk', 'seconds')}))
