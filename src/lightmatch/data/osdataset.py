import hashlib,json
from pathlib import Path
import numpy as np
import cv2,torch
from lightmatch.identity import sha256
from lightmatch.evaluation.registration_metrics import reference_support
from .protocol import audit

def online_affine(pair_id,token,base_seed=20261204):
    seed=int.from_bytes(hashlib.sha256(f'{base_seed}/{pair_id}/{token}/OS8044-online-v1'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    a=np.deg2rad(rng.uniform(-10,10));scale=rng.uniform(.9,1.1);t=rng.uniform(-16,16,2);sx,sy=np.tan(np.deg2rad(rng.uniform(-5,5,2)))
    linear=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@np.array([[1,sx],[sy,1]])*scale
    center=np.array([127.5,127.5]);return np.column_stack((linear,center+t-linear@center))

class OSData:
    """All metadata readable. Foundation mode can decode <=4 distinct module_train pairs only."""
    def __init__(self,root,dataset_root,parent_plan,mode='foundation'):
        if mode not in ('foundation','formal_train'):raise ValueError('Unknown access policy')
        self.root=Path(root);self.dataset_root=Path(dataset_root);self.mode=mode;self.opened=set();self.decoded=[]
        self.audit=audit(root);self.roles=json.loads((self.root/'protocols/subsets/subset_plan.json').read_text())['roles']
        self.protocol=json.loads((self.root/'protocols/module_v3.json').read_text())
        if sha256(parent_plan)!=self.protocol['frozen_references']['files']['plan.json']['sha256']:raise ValueError('Parent plan identity mismatch')
        self.parent=json.loads(Path(parent_plan).read_text())['train']
        if len(self.parent)!=8044:raise ValueError('Parent train count')
        index={x['pair_id']:x for x in self.parent}
        for rows in self.roles.values():
            if any(index.get(x['pair_id'])!=x for x in rows):raise ValueError('Subset differs from parent plan')
        self.instances=json.loads((self.root/'protocols/subsets/evaluation_instances.json').read_text())['instances']
    def presentations(self,epoch,start=0):
        selected={x['pair_id'] for x in self.roles['module_train']}
        permutation=torch.randperm(8044,generator=torch.Generator().manual_seed(20261204+epoch)).tolist()
        for position in range(start,8044):
            row=self.parent[permutation[position]]
            if row['pair_id'] in selected:yield position,row,epoch*8044+position
    def load(self,role,row,*,token=None):
        if role not in self.roles or row not in self.roles[role]:raise ValueError('Unknown sample identity')
        if role=='module_test' or (self.mode=='foundation' and role!='module_train'):raise PermissionError('Split image access forbidden in this phase')
        if self.mode=='foundation' and row['pair_id'] not in self.opened and len(self.opened)>=4:raise PermissionError('Foundation maximum four distinct training pairs')
        if role=='module_train' and token is None:raise ValueError('Explicit parent presentation token required')
        images=[]
        for modality in ('optical','sar'):
            rel=Path(row[modality+'_path'])
            path=(self.dataset_root/rel).resolve()
            if rel.is_absolute() or not path.is_relative_to(self.dataset_root.resolve()):raise ValueError('Image path escapes dataset root')
            if sha256(path)!=row[modality+'_sha256']:raise ValueError('Image SHA256 mismatch')
            im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape!=(256,256) or im.dtype!=np.uint8:raise ValueError('Decode contract')
            images.append(im);self.decoded.append(dict(pair_id=row['pair_id'],role=role,modality=modality))
        self.opened.add(row['pair_id'])
        if role=='module_train':matrix=online_affine(row['pair_id'],token)
        else:matrix=next(x['A_forward'] for x in self.instances[role] if x['pair_id']==row['pair_id'])
        matrix=np.asarray(matrix,dtype=np.float64)
        aug=cv2.warpAffine(images[1],matrix,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        m0,m1=reference_support(matrix)
        return dict(image0=torch.from_numpy(images[0].copy())[None,None].float()/255,image1=torch.from_numpy(aug.copy())[None,None].float()/255,mask0=torch.from_numpy(m0)[None],mask1=torch.from_numpy(m1)[None],reference=torch.tensor(np.vstack([matrix,[0,0,1]]),dtype=torch.float32),pair_id=row['pair_id'],supervision_quality='nominal_geometry_not_physical_ground_truth')
