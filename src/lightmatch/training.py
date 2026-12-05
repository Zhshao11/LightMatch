"""Single production accumulation loop, also exercised by synthetic replay tests."""
import torch
from lightmatch.data.inputs import prediction_inputs, supervision_masks
from lightmatch.losses.supervision import training_loss


def train_presentations(model, optimizer, scheduler, dataset, epoch, cursor, *,
                        device='cpu', effective_batch=4, seed=20261204, on_boundary=None,
                        on_presentation=None):
    if effective_batch < 1 or cursor.get('accumulation', 0) != 0:
        raise ValueError('Resume only at a cleared effective-batch boundary')
    if any(p.grad is not None for group in optimizer.param_groups for p in group['params']):
        raise ValueError('Unexpected pending gradients at epoch/resume entry')
    presentations = list(dataset.presentations(epoch, cursor['parent_cursor']))
    records = []
    model.train()
    for start in range(0, len(presentations), effective_batch):
        group = presentations[start:start+effective_batch]
        for position, row, token in group:
            sample = dataset.load('module_train', row, token=token)
            identity = dict(seed=seed, pair_id=sample['pair_id'], presentation_token=token)
            output = model(**prediction_inputs(sample, device))
            loss, detail = training_loss(model, output, sample['reference'].to(device),
                sampling_identity=identity, supervision_support_masks=supervision_masks(sample, device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            (loss/len(group)).backward()
            cursor.update(epoch=epoch, parent_cursor=position+1,
                          presentations=cursor['presentations']+1,
                          accumulation=cursor.get('accumulation', 0)+1)
            record = dict(parent_position=position, pair_id=sample['pair_id'],
                          presentation_token=token, loss=float(loss.detach()), **detail)
            records.append(record)
            if on_presentation is not None:
                on_presentation(record)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        cursor['accumulation'] = 0
        cursor['updates'] = cursor.get('updates', 0)+1
        if on_boundary is not None and on_boundary(cursor):
            break
    return records
