from common import *
import argparse,time,platform,collections
from lightmatch.models.matcher import LightMatch
from lightmatch.identity import run_identity
from lightmatch.evaluation import registration_metrics as core
from torch.utils.flop_counter import FlopCounterMode,flop_registry
from torch.utils._python_dispatch import TorchDispatchMode

class Operators(TorchDispatchMode):
    def __init__(self):self.calls=collections.Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.calls[str(func._overloadpacket)]+=1
        return func(*args,**(kwargs or {}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--physical-gpu');a=p.parse_args();cfg=setup();cuda=a.device.startswith('cuda')
    if cuda and not a.physical_gpu:raise ValueError('Explicit GPU UUID required')
    if cuda:core.gpu_exclusive(a.physical_gpu)
    model=LightMatch(cfg).to(a.device).eval();data,_=synthetic(a.device,256)
    def sync():
        if cuda:torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(2):model(**data)
        sync()
        if cuda:torch.cuda.reset_peak_memory_stats()
        records=[]
        for _ in range(3):
            sync();start=time.perf_counter();out=model(**data);sync();records.append((time.perf_counter()-start)*1000)
        measured_peaks=dict(allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else None,reserved_MiB=torch.cuda.max_memory_reserved()/2**20 if cuda else None)
        instrumented=model(**data,diagnostics=True)
        counter=FlopCounterMode(display=False);counter.mod_tracker=core.GlobalOnlyTracker()
        with counter:model(**data)
        ops=Operators()
        with ops:model(**data)
    if cuda:core.gpu_exclusive(a.physical_gpu)
    supported_ops={str(op) for op in flop_registry}
    record=dict(kind='synthetic_engineering_diagnostic_not_formal_metrics',identity=run_identity(ROOT,cfg,model,dict(kind='synthetic',size=256,seed=cfg['seed'])),parameters=core.count_parameters(model),device=a.device,gpu_metadata=core.gpu_metadata(a.physical_gpu) if cuda else None,forward_ms=records,warmup=2,repeats=3,diagnostics=instrumented['diagnostics'],peak=measured_peaks,registered_forward_GFLOPs=counter.get_total_flops()/1e9,registered_breakdown={str(k):int(v) for k,v in counter.flop_counts['Global'].items()},observed_packets_without_direct_formula_includes_decomposed_wrappers={k:v for k,v in ops.calls.items() if k not in supported_ops},scope='1MAC=2FLOPs; excludes elementwise,normalization,softmax,bilinear_gather,indexing,argsort,transfers,OpenCV; no opaque custom CUDA kernels',environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,cpu_threads=torch.get_num_threads(),opencv_threads=cv2.getNumThreads(),precision='FP32',TF32=False,cudnn_benchmark=False,CPU_exclusive=False,deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),optimizer_objects=0)
    write_json(ROOT/('outputs/foundation_v0/diagnostic_'+('gpu' if cuda else 'cpu')+'.json'),record);print(json.dumps(record,indent=2))
