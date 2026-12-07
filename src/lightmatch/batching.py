"""Identity-preserving pair split/collation; no change to matching algorithms."""
import torch
from lightmatch.data.inputs import prediction_inputs,supervision_masks


def pair_outputs(output):
    return output['pair_outputs'] if 'pair_outputs' in output else [output]


def collate_training_pairs(samples,*,device,seed):
    if not samples:raise ValueError('Cannot collate an empty image batch')
    ids=[sample['pair_id'] for sample in samples]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate sample IDs in one batch')
    prepared=[prediction_inputs(sample,device) for sample in samples]
    inputs={key:torch.cat([sample[key] for sample in prepared],dim=0) for key in prepared[0]}
    inputs['sample_ids']=ids
    matrices=torch.stack([sample['reference'].to(device) for sample in samples])
    masks=tuple(torch.cat([supervision_masks(sample,device)[side] for sample in samples]) for side in (0,1))
    identities=[dict(seed=seed,pair_id=sample['pair_id'],presentation_token=sample['presentation_token']) for sample in samples]
    return inputs,matrices,masks,identities
