"""E122 amendment 9, post hoc (2026-12-11): why the equal-weight average of the fine-tuned AI and the expert-lesion
classifier is right on FGADR test. Links each model's confidence (probability given to its own call) to the
combination outcome: (1) on disagreeing images, how often the combination takes the call of the more confident model;
(2) on images where exactly one model is right, combination accuracy by who is more confident and by confidence-gap
group (right model minus wrong model); (3) mean confidence when right / wrong per model.
Gap-group edges (0.05, 0.2) were chosen after the results of amendment 9 were seen: post hoc.

Usage: python src/analyze_fgadr_combination_confidence_mechanism.py \
  | tee artifacts/runs/fgadr_combination_confidence_mechanism_v09/fgadr_combination_confidence_mechanism_results_v01.txt   (CPU)
Inputs are the same row-level files as src/analyze_fgadr_ai_lesion_agreement.py and stay in
work/e122_fgadr/ (FGADR: non-commercial research use,
no redistribution). Only aggregate counts are printed.
"""
import glob
import numpy as np
import pandas as pd

E = 'work/e122_fgadr'
LESION_MODEL = 'GT (6 lesions, count+area)'
GAP_EDGES = [-1.0, -0.2, -0.05, 0.05, 0.2, 1.0]
GAP_LABELS = ['wrong surer by >=0.2', 'wrong surer by 0.05-0.2', 'similar (|gap| < 0.05)',
              'right surer by 0.05-0.2', 'right surer by >=0.2']


def load():
    t = pd.read_csv(f'{E}/grade_from_lesions_test_probabilities.csv')
    lesion = t[[f'{LESION_MODEL}|p{k}' for k in range(5)]].to_numpy()
    files = sorted(glob.glob(f'{E}/image_ai_finetune/predictions_test_seed-*.csv'))
    ai = np.mean([pd.read_csv(p).set_index('image_id').loc[t.image_id][[f'probability_{k}' for k in range(5)]].to_numpy()
                  for p in files], 0)
    return t.grade.to_numpy(), ai, lesion, len(files)


def main():
    y, ai, lesion, n_seeds = load()
    comb = (ai + lesion) / 2
    a, l, c = ai.argmax(1), lesion.argmax(1), comb.argmax(1)
    conf_a, conf_l = ai.max(1), lesion.max(1)
    print(f'FGADR test images {len(y)}; AI = mean of {n_seeds} seeds; lesion model = {LESION_MODEL}; combination = equal average')

    dis = a != l
    surer_call = np.where(conf_a >= conf_l, a, l)
    print(f'\n[1] disagreeing images {dis.sum()}: combination = call of the more confident model {(c == surer_call)[dis].sum()}'
          f' ({(c == surer_call)[dis].mean():.3f}); combination = neither call {((c != a) & (c != l))[dis].sum()}')

    one = dis & ((a == y) != (l == y))
    right_conf = np.where(a == y, conf_a, conf_l)
    wrong_conf = np.where(a == y, conf_l, conf_a)
    right_surer = right_conf > wrong_conf
    print(f'\n[2] exactly one model right: {one.sum()} images')
    for name, m in [('all', one), ('only AI right', one & (a == y)), ('only lesion model right', one & (l == y))]:
        for who, mm in [('right model surer', m & right_surer), ('wrong model surer', m & ~right_surer)]:
            print(f'  {name:24s} {who:18s} n {mm.sum():3d}  combination right {(c == y)[mm].sum():3d}')
    gap = (right_conf - wrong_conf)[one]
    groups = pd.cut(gap, GAP_EDGES, labels=GAP_LABELS)
    table = pd.DataFrame({'group': groups, 'right': (c == y)[one]}).groupby('group', observed=False).right.agg(['size', 'sum'])
    table.columns = ['images', 'combination_right']
    print('\n  combination accuracy by confidence gap (right model - wrong model):')
    print(table.to_string())
    rest = dis & (a != y) & (l != y)
    print(f'\n  disagreeing, both wrong: {rest.sum()} images, combination right {(c == y)[rest].sum()}')

    print('\n[3] mean confidence (probability given to own call), all test images:')
    for name, pred, conf in [('AI', a, conf_a), ('lesion model', l, conf_l)]:
        print(f'  {name:13s} right {conf[pred == y].mean():.3f} (n {(pred == y).sum()})  wrong {conf[pred != y].mean():.3f} (n {(pred != y).sum()})')
    for name, m in [('only AI right', one & (a == y)), ('only lesion model right', one & (l == y))]:
        print(f'  {name:24s} AI {conf_a[m].mean():.3f}  lesion model {conf_l[m].mean():.3f}  (n {m.sum()})')


if __name__ == '__main__':
    main()
