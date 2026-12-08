"""Read HDF5 metadata/tensors only; never deserialize or construct a model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def safe(value):
    if isinstance(value,bytes):return value.decode('utf-8',errors='replace')
    if isinstance(value,np.ndarray):return [safe(v) for v in value.tolist()]
    if isinstance(value,np.generic):return safe(value.item())
    if isinstance(value,(list,tuple)):return [safe(v) for v in value]
    if isinstance(value,(str,float,int,bool)) or value is None:return value
    return str(value)


def main():
    p=argparse.ArgumentParser();p.add_argument('weight');p.add_argument('--output',required=True);args=p.parse_args()
    weight=Path(args.weight);output=Path(args.output)
    if output.exists():raise FileExistsError('Do not overwrite an existing static audit')
    before=sha256(weight);datasets=[];group_attrs={};links=[]
    with h5py.File(weight,'r') as f:
        root_attrs={name:safe(value) for name,value in f.attrs.items()}
        def visit(name,obj):
            if isinstance(obj,h5py.Group):
                if obj.attrs:group_attrs[name]={k:safe(v) for k,v in obj.attrs.items()}
                for child in obj:
                    link=obj.get(child,getlink=True)
                    if isinstance(link,(h5py.ExternalLink,h5py.SoftLink)):
                        links.append(dict(path=name+'/'+child,kind=type(link).__name__))
            elif isinstance(obj,h5py.Dataset):
                value=obj[()]
                numeric=np.issubdtype(obj.dtype,np.number)
                record=dict(path=name,shape=list(obj.shape),dtype=str(obj.dtype),elements=int(obj.size),
                    tensor_bytes=int(obj.size*obj.dtype.itemsize),numeric=bool(numeric))
                if numeric:
                    record.update(finite=bool(np.isfinite(value).all()),minimum=float(np.min(value)) if value.size else None,
                                  maximum=float(np.max(value)) if value.size else None,
                                  tensor_sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
                datasets.append(record)
        f.visititems(visit)
        roots=list(f.keys())
    after=sha256(weight)
    if before!=after:raise RuntimeError('Read-only audit changed file identity')
    first_convolutions=[d for d in datasets if 'entry_flow_conv1_1' in d['path'] and 'kernel' in d['path']]
    semantic_heads=[d for d in datasets if 'logits_semantic' in d['path']]
    result=dict(schema='lightmatch.teacher_hdf5_static_audit.v1',file=weight.name,file_bytes=weight.stat().st_size,
        file_sha256=before,signature='HDF5',file_unchanged_after_read=True,
        root_attributes=root_attrs,root_groups=roots,group_attributes=group_attrs,datasets=datasets,
        summary=dict(root_layer_name_count=len(root_attrs.get('layer_names',[])),dataset_count=len(datasets),
            total_stored_elements=sum(d['elements'] for d in datasets),total_tensor_bytes=sum(d['tensor_bytes'] for d in datasets),
            all_numeric_tensors_finite=all(d.get('finite',False) for d in datasets if d['numeric']),
            first_convolution_tensors=first_convolutions,semantic_head_tensors=semantic_heads,
            model_config_present='model_config' in root_attrs,training_config_present='training_config' in root_attrs,
            optimizer_weights_present='optimizer_weights' in roots,external_or_soft_links=links),
        environment=dict(python=sys.version,h5py=h5py.__version__,numpy=np.__version__,torch_imported='torch' in sys.modules,
                         tensorflow_imported='tensorflow' in sys.modules),
        limitations=['Static shapes do not prove class names/order or semantic quality',
                    'Stored tensors are not proof of strict complete loading into a model',
                    'No official publisher SHA256 supplied for authenticity comparison'],
        counters=dict(real_image_reads=0,teacher_forwards=0,matcher_forwards=0,parameter_updates=0,model_constructions=0))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(file_sha256=before,summary=result['summary'],environment=result['environment']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
