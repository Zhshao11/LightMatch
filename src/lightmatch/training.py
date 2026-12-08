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


def train_actual_batches(model,optimizer,scheduler,dataset,epoch,cursor,*,device='cpu',actual_batch=4,
                         drop_last=True,seed=20261204,on_boundary=None,on_presentation=None,teacher=None):
    """One genuinely batched forward, one backward, and one update per batch.

    Old train_presentations remains a named legacy accumulation routine for its
    regression tests; the formal CLI now calls this function instead.
    """
    from lightmatch.batching import collate_training_pairs
    if actual_batch<1 or cursor.get('accumulation',0)!=0:raise ValueError('Actual-batch boundary required')
    if any(p.grad is not None for group in optimizer.param_groups for p in group['params']):raise ValueError('Pending gradients')
    presentations=list(dataset.presentations(epoch,cursor['parent_cursor']));records=[]
    model.train()
    for start in range(0,len(presentations),actual_batch):
        group=presentations[start:start+actual_batch]
        if len(group)<actual_batch and drop_last:
            cursor['dropped_presentations']=cursor.get('dropped_presentations',0)+len(group)
            cursor['parent_cursor']=group[-1][0]+1
            break
        samples=[]
        for position,row,token in group:
            sample=dataset.load('module_train',row,token=token)
            if sample.get('pair_id')!=row['pair_id']:raise ValueError('Dataset sample identity mismatch')
            sample=dict(sample,presentation_token=token);samples.append(sample)
        inputs,matrices,masks,identities=collate_training_pairs(samples,device=device,seed=seed)
        output=model(**inputs)
        loss,detail=training_loss(model,output,matrices if len(group)>1 else matrices[0],
              sampling_identity=identities if len(group)>1 else identities[0],
              supervision_support_masks=masks,teacher=teacher,images=(inputs['image0'],inputs['image1']))
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite batch loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite batch gradient')
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:scheduler.step()
        cursor.update(epoch=epoch,parent_cursor=group[-1][0]+1,presentations=cursor['presentations']+len(group),
                      accumulation=0,updates=cursor.get('updates',0)+1)
        per_pair=detail['pair_details'] if len(group)>1 else [detail]
        for (position,row,token),pair_detail in zip(group,per_pair):
            record=dict(parent_position=position,pair_id=row['pair_id'],presentation_token=token,
                        actual_batch=len(group),batch_loss=float(loss.detach()),**pair_detail)
            records.append(record)
            if on_presentation is not None:on_presentation(record)
        if on_boundary is not None and on_boundary(cursor):break
    return records
