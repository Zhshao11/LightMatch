"""Module-v3 summaries are labelled separately from the eight-column full track."""
import numpy as np
from .registration_metrics import summarize_accuracy

def summarize_module(rows,expected_ids,groups,*,repeats=2000,seed=20261204):
    if repeats<1:raise ValueError('Bootstrap repeats must be positive')
    summary=summarize_accuracy(rows,expected_ids)
    group_ids=sorted({groups[p] for p in expected_ids})
    successes=np.array([sum(r['rmse_px'] is not None and r['rmse_px']<5 for r in rows if groups[r['pair_id']]==g) for g in group_ids])
    counts=np.array([sum(groups[p]==g for p in expected_ids) for g in group_ids])
    rng=np.random.default_rng(seed);values=[]
    for _ in range(repeats):
        sampled=rng.integers(0,len(group_ids),size=len(group_ids))
        values.append(100*successes[sampled].sum()/counts[sampled].sum())
    summary.update(SR3_percent=100*sum(r['rmse_px'] is not None and r['rmse_px']<3 for r in rows)/len(rows),SR5_CI95_percent=np.quantile(values,[.025,.975],method='linear').tolist(),bootstrap=dict(repeats=repeats,seed=seed,groups=len(group_ids),group_order='lexical',scope='distributed512_parent_conditional_not_scene_or_seed_generalization'))
    return summary
