from common import *
import argparse,time
from lightmatch.models.matcher import LightMatch
from lightmatch.losses.supervision import training_loss
from lightmatch.identity import run_identity,state_hash,save_checkpoint,load_checkpoint
from lightmatch.data.protocol import audit

def optimizer_for(model,cfg):
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay'])
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)

def update(model,opt,loss):
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
    opt.step();opt.zero_grad(set_to_none=True)

def smoke(args,cfg):
    if not 1<=args.steps<=5:raise ValueError('Synthetic updates must be 1..5')
    model=LightMatch(cfg).to(args.device).train();opt,sched=optimizer_for(model,cfg)
    data,matrix=synthetic(args.device);before=state_hash(model);records=[]
    initial={name:p.detach().clone() for name,p in model.named_parameters()}
    # Bounded training-mode forward/backward warmup, no parameter update.
    warm_output=model(**data);warm_loss,_=training_loss(model,warm_output,matrix);warm_loss.backward();opt.zero_grad(set_to_none=True)
    if args.device.startswith('cuda'):torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter();output=model(**data);loss,detail=training_loss(model,output,matrix)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward()
        gradients={name:float(sum((p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None),torch.tensor(0.,device=args.device)).sqrt()) for name,module in [('backbone',model.backbone),('context',model.context),('coarse',model.coarse),('fine',model.fine)]}
        if not all(np.isfinite(v) and v>0 for v in gradients.values()):raise RuntimeError('Missing/nonfinite branch gradient: '+str(gradients))
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
        opt.step();opt.zero_grad(set_to_none=True);sched.step()
        if args.device.startswith('cuda'):torch.cuda.synchronize()
        records.append(dict(step=step,loss=float(loss.detach()),gradients=gradients,elapsed_ms=(time.perf_counter()-start)*1000,**detail))
    changed={branch:sum(not torch.equal(initial[n],p.detach()) for n,p in model.named_parameters() if n.startswith(branch+'.')) for branch in ('backbone','context','coarse','fine')}
    if not all(changed.values()):raise RuntimeError('Expected branch parameters unchanged')
    identity=run_identity(ROOT,cfg,model,dict(kind='synthetic_translation',seed=cfg['seed'],shape=list(data['image0'].shape),reference='translate_x_2px'))
    save_checkpoint(ROOT/'.local/synthetic_smoke.pt',model,opt,sched,identity,dict(epoch=0,parent_cursor=0,presentations=args.steps,accumulation=0))
    result=dict(identity=identity,steps=args.steps,records=records,changed_parameter_tensors=changed,initial_state_sha256=before,final_state_sha256=state_hash(model),real_training_updates=0,warmup_forward_backward=1,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else None,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if args.device.startswith('cuda') else None)
    write_json(ROOT/args.output,result);print(json.dumps(result,indent=2))

def formal(args,cfg):
    if not cfg['execution']['allow_formal_training']:raise PermissionError('Review gate: enable allow_formal_training in a new reviewed config first')
    from lightmatch.data.osdataset import OSData
    from lightmatch.evaluation.adapter import evaluate
    from lightmatch.evaluation.module_summary import summarize_module
    ds=OSData(ROOT,os.environ['DATASET_ROOT'],os.environ['FULL_REFERENCE_DIR']+'/plan.json',mode='formal_train')
    model=LightMatch(cfg).to(args.device);opt,sched=optimizer_for(model,cfg)
    identity=run_identity(ROOT,cfg,model,ds.audit['identity'])
    cursor=dict(epoch=0,parent_cursor=0,presentations=0,accumulation=0,best_sr=-1.,best_epoch=None)
    if args.resume:cursor=load_checkpoint(args.resume,model,opt,sched,identity)
    batch=cfg['optimizer']['effective_batch'];checkpoint_dir=Path(args.checkpoint_dir)
    for epoch in range(cursor['epoch'],cfg['execution']['epochs']):
        model.train();opt.zero_grad(set_to_none=True);pending=0
        presentations=list(ds.presentations(epoch,cursor['parent_cursor'] if epoch==cursor['epoch'] else 0))
        for rank,(position,row,token) in enumerate(presentations):
            sample=ds.load('module_train',row,token=token)
            inputs={k:v.to(args.device) for k,v in sample.items() if k in ('image0','image1','mask0','mask1')}
            output=model(**inputs);loss,_=training_loss(model,output,sample['reference'].to(args.device))
            # Last partial effective batch uses its real denominator; no dropped samples.
            group_start=(rank//batch)*batch;denom=min(batch,len(presentations)-group_start)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            (loss/denom).backward();pending+=1;cursor.update(epoch=epoch,parent_cursor=position+1,presentations=cursor['presentations']+1)
            if pending==denom:
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
                opt.step();opt.zero_grad(set_to_none=True);sched.step();pending=0
                cursor['accumulation']=0
                if (rank+1)%100==0:save_checkpoint(checkpoint_dir/'latest.pt',model,opt,sched,run_identity(ROOT,cfg,model,ds.audit['identity']),cursor)
        model.eval();rows=[]
        with torch.inference_mode():
            for row in ds.roles['module_val']:
                s=ds.load('module_val',row);out=model(**{k:v.to(args.device) for k,v in s.items() if k in ('image0','image1','mask0','mask1')})
                rows.append(evaluate(out,s['pair_id'],s['reference'].numpy(),s['mask0'][0].numpy(),s['mask1'][0].numpy()))
        summary=summarize_module(rows,[x['pair_id'] for x in ds.roles['module_val']],json.loads((ROOT/'protocols/subsets/groups.json').read_text()))
        write_json(checkpoint_dir/f'validation_epoch_{epoch}.json',dict(summary=summary,rows=rows))
        better=summary['SR_percent']>cursor['best_sr']
        if better:cursor.update(best_sr=summary['SR_percent'],best_epoch=epoch)
        cursor.update(epoch=epoch+1,parent_cursor=0)
        identity=run_identity(ROOT,cfg,model,ds.audit['identity'])
        save_checkpoint(checkpoint_dir/f'epoch_{epoch}.pt',model,opt,sched,identity,cursor)
        save_checkpoint(checkpoint_dir/'latest.pt',model,opt,sched,identity,cursor)
        if better:save_checkpoint(checkpoint_dir/'best.pt',model,opt,sched,identity,cursor)
    print('Training budget complete; module_test remains sealed. Explicit future evaluation review required.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/foundation_v0.json');p.add_argument('--device',default='cpu');p.add_argument('--synthetic-smoke',action='store_true');p.add_argument('--execute-formal',action='store_true');p.add_argument('--steps',type=int,default=2);p.add_argument('--resume');p.add_argument('--checkpoint-dir',default='.local/checkpoints');p.add_argument('--output',default='outputs/foundation_v0/synthetic_smoke.json');args=p.parse_args();cfg=setup(args.config)
    if args.synthetic_smoke and args.execute_formal:raise ValueError('Select one execution mode')
    if args.synthetic_smoke:smoke(args,cfg)
    elif args.execute_formal:formal(args,cfg)
    else:print(json.dumps(dict(mode='safe_preflight',protocol=audit(ROOT),formal_enabled=cfg['execution']['allow_formal_training']),indent=2))
