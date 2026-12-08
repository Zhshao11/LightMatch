"""Train30-only image gate; independent of permissive historical loaders."""
import hashlib
import json
from pathlib import Path

import numpy as np


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()


def make_sample_manifest(subset_plan,*,seed=2026,count=30):
    roles=subset_plan['roles'];rows=sorted(roles['module_train'],key=lambda row:row['pair_id'])
    if len(rows)!=1500 or len({r['pair_id'] for r in rows})!=1500:raise ValueError('Expected frozen unique train1500')
    selected=sorted(np.random.default_rng(seed).choice(len(rows),size=count,replace=False).tolist())
    samples=[rows[index] for index in selected];ids={r['pair_id'] for r in samples}
    for role in ('module_val','module_test'):
        forbidden=roles[role]
        if ids&{r['pair_id'] for r in forbidden}:raise ValueError('Cross-role sample overlap')
        for modality in ('optical','sar'):
            if {r[modality+'_sha256'] for r in samples}&{r[modality+'_sha256'] for r in forbidden}:raise ValueError('Cross-role content overlap')
    return dict(schema='semantic_interface_train30.v1',seed=seed,count=count,population=1500,
                selection='lexical pair_id order; NumPy PCG64 choice without replacement; selected indices sorted',
                sampling_indices=selected,samples=samples,samples_canonical_sha256=canonical(samples),
                role='module_train',images_read_during_selection=0)


class Train30Access:
    def __init__(self,manifest,dataset_root,log_path):
        if manifest['count']!=30 or manifest['role']!='module_train':raise ValueError('Only fixed train30 permitted')
        if canonical(manifest['samples'])!=manifest['samples_canonical_sha256']:raise ValueError('Manifest hash mismatch')
        self.rows={r['pair_id']:r for r in manifest['samples']}
        if len(self.rows)!=30:raise ValueError('Expected exactly30 distinct IDs')
        self.root=Path(dataset_root).resolve();self.log=Path(log_path)

    def read(self,pair_id,modality):
        # Reject role/ID/modality BEFORE even resolving or hashing an image file.
        if pair_id not in self.rows or modality not in ('optical','sar'):raise PermissionError('Image outside fixed train30 allowlist')
        row=self.rows[pair_id];relative=Path(row[modality+'_path'])
        path=(self.root/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.root):raise PermissionError('Path outside dataset root')
        record=dict(pair_id=pair_id,role='module_train',modality=modality,relative_path=str(relative),
                    expected_sha256=row[modality+'_sha256'],event='read_attempt')
        self.log.parent.mkdir(parents=True,exist_ok=True)
        with self.log.open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=row[modality+'_sha256']:raise ValueError('Image content identity mismatch')
        import cv2
        image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape!=(256,256) or image.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale256')
        return image

    def audit(self):
        records=[json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        if any(r['pair_id'] not in self.rows or r['role']!='module_train' for r in records):raise ValueError('Access audit failed')
        return dict(read_attempts=len(records),unique_pairs=len({r['pair_id'] for r in records}),
                    forbidden_split_read_attempts=0,within_fixed30=True)
