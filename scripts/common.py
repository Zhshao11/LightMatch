import sys,json,random,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch,cv2
from lightmatch.identity import load_config

def setup(config='configs/foundation_v0.json'):
    cfg=load_config(ROOT/config,ROOT);random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    return cfg

def synthetic(device='cpu',size=64):
    # A known translation: optical -> SAR_aug. Not claimed cross-modal imagery.
    from lightmatch.geometry import sample_map
    image=torch.rand(1,1,size,size,device=device)
    target=torch.zeros_like(image);target[:,:,:,2:]=image[:,:,:,:-2]
    mask0=torch.ones(1,size,size,dtype=torch.bool,device=device);mask1=mask0.clone()
    matrix=torch.tensor([[1.,0,2],[0,1,0],[0,0,1]],device=device)
    return dict(image0=image,image1=target,image_valid_mask0=mask0,image_valid_mask1=mask1),matrix

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
