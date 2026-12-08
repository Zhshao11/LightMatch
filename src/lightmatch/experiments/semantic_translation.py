"""Frozen semantic-interface translation diagnostic, independent of LightMatch.

No model, teacher, optimizer for learnable parameters, or dataset is imported.
SciPy Powell changes only a two-element geometric translation vector.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import minimize


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def array_digest(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def readonly(value,dtype=None):
    value=np.array(value,dtype=dtype,copy=True);value.setflags(write=False)
    return value


def affine(matrix):
    a=np.asarray(matrix,dtype=np.float64)
    if a.shape==(2,3):a=np.vstack((a,[0.,0.,1.]))
    if (a.shape!=(3,3) or not np.isfinite(a).all() or
        not np.allclose(a[2],[0,0,1],atol=1e-12,rtol=0) or abs(np.linalg.det(a[:2,:2]))<1e-12):
        raise ValueError('Finite nonsingular affine matrix required')
    return a.copy()


def translation(xy):
    xy=np.asarray(xy,dtype=np.float64)
    if xy.shape!=(2,) or not np.isfinite(xy).all():raise ValueError('Finite xy translation required')
    a=np.eye(3);a[:2,2]=xy
    return a


def project(points,matrix):
    points=np.asarray(points,dtype=np.float64).reshape(-1,2)
    return points@np.asarray(matrix)[:2,:2].T+np.asarray(matrix)[:2,2]


def experiment_transform(original,optical_preprocess,sar_preprocess):
    return affine(sar_preprocess)@affine(original)@np.linalg.inv(affine(optical_preprocess))


def resize_crop_matrix(original_hw,resized_hw,crop_xy=(0.,0.),padding_xy=(0.,0.)):
    """align_corners=False pixel centers, then crop, then left/top padding."""
    h,w=original_hw;rh,rw=resized_hw
    if min(h,w,rh,rw)<=0:raise ValueError('Positive raster sizes required')
    scale=np.array([rw/w,rh/h],float)
    a=np.eye(3);a[0,0],a[1,1]=scale
    a[:2,2]=(scale-1)/2-np.asarray(crop_xy)+np.asarray(padding_xy)
    return a


def restore_labels(labels,experiment_to_labels,output_hw,*,ignore=-1):
    """Nearest pixel center; half ties round up. Outside label support is ignore."""
    labels=np.asarray(labels)
    if labels.ndim!=2 or not np.issubdtype(labels.dtype,np.integer):raise ValueError('Integer 2D labels required')
    if ((labels<0)&(labels!=ignore)).any():raise ValueError('Unknown labels must be mapped to the single ignore ID')
    h,w=output_hw;y,x=np.mgrid[:h,:w]
    q=project(np.column_stack((x.ravel(),y.ravel())),affine(experiment_to_labels))
    ij=np.floor(q+.5).astype(np.int64);lh,lw=labels.shape
    valid=(ij[:,0]>=0)&(ij[:,0]<lw)&(ij[:,1]>=0)&(ij[:,1]<lh)
    result=np.full(h*w,ignore,np.int64);result[valid]=labels[ij[valid,1],ij[valid,0]]
    return result.reshape(h,w)


def common_labels(raw,mapping,*,valid=None,ignore=-1):
    raw=np.asarray(raw)
    if raw.ndim!=2 or not np.issubdtype(raw.dtype,np.integer):raise ValueError('Integer 2D labels required')
    output=np.full(raw.shape,ignore,np.int64)
    for source,target in mapping.items():
        if int(target)<0:raise ValueError('Common class IDs must be nonnegative')
        output[raw==int(source)]=int(target)
    if valid is not None:
        valid=np.asarray(valid)
        if valid.shape!=raw.shape or valid.dtype!=bool:raise ValueError('Boolean image validity shape mismatch')
        output[~valid]=ignore
    return output


def extract_interfaces(labels,*,ignore=-1):
    """4-neighbor class changes at midpoints, excluding ignore and outer frame."""
    labels=np.asarray(labels)
    if labels.ndim!=2 or not np.issubdtype(labels.dtype,np.integer):raise ValueError('Integer 2D labels required')
    parts={}
    for axis in (0,1):
        a=labels[:-1,:] if axis==0 else labels[:,:-1]
        b=labels[1:,:] if axis==0 else labels[:,1:]
        valid=(a!=b)&(a!=ignore)&(b!=ignore)
        y,x=np.nonzero(valid)
        for yy,xx in zip(y,x):
            key=tuple(sorted((int(a[yy,xx]),int(b[yy,xx]))))
            parts.setdefault(key,[]).append((float(xx)+(.5 if axis==1 else 0.),float(yy)+(.5 if axis==0 else 0.)))
    return {key:readonly(parts[key],np.float64).reshape(-1,2) for key in sorted(parts)}


def stratified_indices(points,hw,budget,seed,*,strata=(8,8)):
    """Fixed round-robin over seeded spatial cells; no residual-based choices."""
    points=np.asarray(points);h,w=hw
    if budget<1:raise ValueError('Positive query budget required')
    if len(points)<=budget:return np.arange(len(points),dtype=np.int64)
    rows,cols=strata;rng=np.random.default_rng(seed)
    bins=np.minimum((points[:,1]*rows/h).astype(int),rows-1)*cols+np.minimum((points[:,0]*cols/w).astype(int),cols-1)
    cells=[rng.permutation(np.flatnonzero(bins==cell)).tolist() for cell in range(rows*cols)]
    order=rng.permutation(rows*cols);selected=[];depth=0
    while len(selected)<budget:
        for cell in order:
            if depth<len(cells[cell]):selected.append(cells[cell][depth])
            if len(selected)==budget:break
        depth+=1
    return np.asarray(selected,dtype=np.int64)


@dataclass(frozen=True)
class Side:
    hw: tuple
    contours: tuple
    points: np.ndarray
    pair_ids: np.ndarray
    weights: np.ndarray
    query_hash: str
    contour_hash: str


def freeze_side(interfaces,keys,hw,budget,seed,strata):
    contours=tuple(readonly(interfaces[key],float) for key in keys)
    all_points=np.concatenate(contours)
    all_ids=np.concatenate([np.full(len(p),i,np.int64) for i,p in enumerate(contours)])
    indices=stratified_indices(all_points,hw,budget,seed,strata=strata)
    points=readonly(all_points[indices]);ids=readonly(all_ids[indices]);weights=readonly(np.ones(len(indices),float))
    return Side(tuple(hw),contours,points,ids,weights,
                digest(dict(points=array_digest(points),pair_ids=array_digest(ids),weights=array_digest(weights))),
                digest([array_digest(p) for p in contours]))


@dataclass(frozen=True)
class FrozenPair:
    keys: tuple
    optical: Side | None
    sar: Side | None
    status: str
    identity: str


def freeze_pair(optical_labels,sar_labels,*,sample_id,seed=2026,budget=512,strata=(8,8),ignore=-1):
    left=extract_interfaces(optical_labels,ignore=ignore);right=extract_interfaces(sar_labels,ignore=ignore)
    keys=tuple(sorted(set(left)&set(right)))
    if not keys:return FrozenPair((),None,None,'NO_COMMON_INTERFACE',digest(dict(sample_id=sample_id,keys=[])))
    def side_seed(name):return int.from_bytes(hashlib.sha256(f'{seed}/{sample_id}/{name}'.encode()).digest()[:8],'little')
    o=freeze_side(left,keys,np.asarray(optical_labels).shape,budget,side_seed('optical'),strata)
    s=freeze_side(right,keys,np.asarray(sar_labels).shape,budget,side_seed('sar'),strata)
    identity=digest(dict(sample_id=sample_id,keys=keys,optical_queries=o.query_hash,sar_queries=s.query_hash,
                         optical_contours=o.contour_hash,sar_contours=s.contour_hash))
    return FrozenPair(keys,o,s,'SINGLE_COMMON_PAIR' if len(keys)==1 else 'MULTIPLE_COMMON_PAIRS',identity)


def distance_field(points,hw):
    """Half-pixel raster: midpoint rasterization is exact, sampling=0.5 px."""
    h,w=hw;points=np.asarray(points,dtype=float).reshape(-1,2)
    if not len(points):raise ValueError('Missing class field is never silently skipped')
    ij=np.rint(points*2).astype(int)
    if not np.allclose(ij,points*2,atol=1e-12,rtol=0):raise ValueError('Interface must lie on half-pixel lattice')
    if ((ij<0).any() or (ij[:,0]>=2*w-1).any() or (ij[:,1]>=2*h-1).any()):raise ValueError('Contour outside raster')
    empty=np.ones((2*h-1,2*w-1),bool);empty[ij[:,1],ij[:,0]]=False
    return readonly(distance_transform_edt(empty,sampling=.5),float)


def query_distance(field,points,hw):
    h,w=hw;points=np.asarray(points,dtype=float).reshape(-1,2)
    finite=np.isfinite(points).all(1);inside=finite&(points[:,0]>=0)&(points[:,0]<=w-1)&(points[:,1]>=0)&(points[:,1]<=h-1)
    diagonal=math.hypot(w-1,h-1)
    d=np.full(len(points),2*diagonal+40.,float)
    if inside.any():d[inside]=map_coordinates(field,[2*points[inside,1],2*points[inside,0]],order=1,prefilter=False,mode='nearest')
    outside=finite&~inside
    if outside.any():
        q=points[outside];nearest=np.clip(q,[0,0],[w-1,h-1])
        d[outside]=diagonal+np.linalg.norm(q-nearest,axis=1)
    return d,dict(out_of_bounds=int(outside.sum()),nonfinite=int((~finite).sum()),total=len(points))


def huber(distance,scale=3.):
    d=np.asarray(distance)
    return np.where(d<=scale,.5*d*d,scale*(d-.5*scale))


@dataclass(frozen=True)
class SolverConfig:
    bounds: tuple=(-20.,20.)
    maxfev: int=300
    xtol: float=1e-3
    ftol: float=1e-6
    huber_px: float=3.


class Objective:
    def __init__(self,pair,initial,method,config=SolverConfig()):
        if pair.status=='NO_COMMON_INTERFACE':raise ValueError(pair.status)
        if method not in ('B','C'):raise ValueError('Expected B or C')
        self.pair=pair;self.initial=affine(initial);self.method=method;self.config=config
        self.calls=0;self.history={}
        def fields(side):
            return (distance_field(np.concatenate(side.contours),side.hw),) if method=='B' else tuple(distance_field(p,side.hw) for p in side.contours)
        self.optical_fields=fields(pair.optical);self.sar_fields=fields(pair.sar)
        self.fairness=dict(pair_identity=pair.identity,keys=pair.keys,optical_query_hash=pair.optical.query_hash,
            sar_query_hash=pair.sar.query_hash,optical_contour_hash=pair.optical.contour_hash,sar_contour_hash=pair.sar.contour_hash,
            solver=config.__dict__,initial_matrix=self.initial.tolist())

    def evaluate(self,u):
        matrix=translation(u)@self.initial
        def direction(source,target,fields,transform):
            projected=project(source.points,transform);distances=np.empty(len(projected));counts=dict(out_of_bounds=0,nonfinite=0,total=len(projected))
            for i in range(len(fields)):
                use=np.ones(len(projected),bool) if self.method=='B' else source.pair_ids==i
                values,details=query_distance(fields[i],projected[use],target.hw)
                distances[use]=values
                for key in ('out_of_bounds','nonfinite'):counts[key]+=details[key]
            loss=float(np.dot(source.weights,huber(distances,self.config.huber_px))/source.weights.sum())
            return loss,counts
        forward,fc=direction(self.pair.optical,self.pair.sar,self.sar_fields,matrix)
        backward,bc=direction(self.pair.sar,self.pair.optical,self.optical_fields,np.linalg.inv(matrix))
        return .5*(forward+backward),dict(optical_to_sar=fc,sar_to_optical=bc)

    def __call__(self,u):
        if self.calls>=self.config.maxfev:raise RuntimeError('Objective budget exceeded')
        result=self.evaluate(u);self.calls+=1;self.history[tuple(np.asarray(u,dtype=float))]=result
        return result[0]

    def solve(self):
        start=time.perf_counter();cfg=self.config
        result=minimize(self,np.zeros(2),method='Powell',bounds=[cfg.bounds,cfg.bounds],
                        options=dict(maxfev=cfg.maxfev,xtol=cfg.xtol,ftol=cfg.ftol))
        key=tuple(result.x)
        if key not in self.history:raise RuntimeError('Solver returned an unevaluated point')
        value,counts=self.history[key]
        if self.calls!=result.nfev or not np.isfinite(result.x).all() or not np.isfinite(value):raise RuntimeError('Invalid solver record')
        return dict(correction=result.x.tolist(),objective=value,nfev=self.calls,success=bool(result.success),
                    solver_status=int(result.status),message=str(result.message),seconds=time.perf_counter()-start,
                    query_counts=counts,matrix=(translation(result.x)@self.initial).tolist(),solver=cfg.__dict__)


def assert_fair(left,right):
    if left.method!='B' or right.method!='C' or left.fairness!=right.fairness:raise ValueError('B/C comparison is not frozen-identical')
    if left.pair is not right.pair:raise ValueError('Use the exact same frozen pair for B and C')
    return digest(left.fairness)


def perturbations():
    output=[dict(magnitude=0.,angle_deg=None,delta=[0.,0.])]
    for radius in (2.,5.,10.):
        for angle in range(0,360,45):
            a=math.radians(angle);output.append(dict(magnitude=radius,angle_deg=angle,delta=[radius*math.cos(a),radius*math.sin(a)]))
    return output


def evaluation_grid(truth,optical_hw,sar_hw,*,grid_hw=(20,20)):
    """GT-supported fixed probes: diagnostic condition, not deployment input."""
    h,w=optical_hw;gh,gw=grid_hw;sh,sw=sar_hw
    y,x=np.meshgrid((np.arange(gh)+.5)*h/gh-.5,(np.arange(gw)+.5)*w/gw-.5,indexing='ij')
    points=np.column_stack((x.ravel(),y.ravel()));target=project(points,affine(truth))
    valid=np.isfinite(target).all(1)&(target[:,0]>=0)&(target[:,0]<=sw-1)&(target[:,1]>=0)&(target[:,1]<=sh-1)
    if not valid.any():raise ValueError('No fixed valid evaluation probes')
    return readonly(points[valid])


def grid_error(matrix,truth,grid):
    error=np.linalg.norm(project(grid,matrix)-project(grid,truth),axis=1)
    if not len(error) or not np.isfinite(error).all():raise ValueError('Invalid grid evaluation')
    return float(error.mean())


def run_pair(pair,truth,*,sample_id,config=SolverConfig(),tolerance=.1):
    if pair.status=='NO_COMMON_INTERFACE':return []
    truth=affine(truth);grid=evaluation_grid(truth,pair.optical.hw,pair.sar.hw);rows=[]
    for index,perturbation in enumerate(perturbations()):
        initial=translation(perturbation['delta'])@truth;initial_error=grid_error(initial,truth,grid)
        b=Objective(pair,initial,'B',config);c=Objective(pair,initial,'C',config);fair=assert_fair(b,c)
        outcomes={'A':dict(correction=[0.,0.],objective=None,nfev=0,success=True,solver_status=0,message='NO_CORRECTION',seconds=0.,query_counts=None,matrix=initial.tolist(),solver=config.__dict__)}
        outcomes.update(B=b.solve(),C=c.solve())
        for method,result in outcomes.items():
            final_error=grid_error(result['matrix'],truth,grid);change=final_error-initial_error
            rows.append(dict(sample_id=sample_id,trial=index,method=method,**perturbation,**result,
                initial_error_px=initial_error,final_error_px=final_error,change='improved' if change < -tolerance else 'worsened' if change > tolerance else 'unchanged',
                common_pair_count=len(pair.keys),optical_queries=len(pair.optical.points),sar_queries=len(pair.sar.points),
                fixed_grid_points=len(grid),fairness_sha256=fair,pair_identity=pair.identity))
    return rows


def aggregate_trials(rows,all_sample_ids):
    """Directions first within pair, then pairs; no trial-level pseudo-replication."""
    if len(set(all_sample_ids))!=len(all_sample_ids):raise ValueError('Duplicate planned sample IDs')
    allowed=set(all_sample_ids);seen=set()
    for row in rows:
        key=(row['sample_id'],row['magnitude'],row['angle_deg'],row['method'])
        if row['sample_id'] not in allowed or key in seen:raise ValueError('Unplanned or duplicate trial identity')
        if row['method'] not in ('A','B','C'):raise ValueError('Unknown method')
        seen.add(key)
    pair_rows=[]
    for sample in all_sample_ids:
        selected=[r for r in rows if r['sample_id']==sample]
        if selected and len(selected)!=75:raise ValueError('An evaluated pair must retain all25 trials and all3 methods')
        for radius in (0.,2.,5.,10.):
            for method in ('A','B','C'):
                group=[r for r in selected if r['magnitude']==radius and r['method']==method]
                if not group:continue
                expected=1 if radius==0 else 8
                if len(group)!=expected:raise ValueError('Incomplete perturbation population')
                pair_rows.append(dict(sample_id=sample,magnitude=radius,method=method,directions=len(group),
                    mean_error_px=float(np.mean([r['final_error_px'] for r in group])),
                    mean_initial_error_px=float(np.mean([r['initial_error_px'] for r in group])),
                    improved_fraction=sum(r['change']=='improved' for r in group)/expected,
                    worsened_fraction=sum(r['change']=='worsened' for r in group)/expected,
                    unchanged_fraction=sum(r['change']=='unchanged' for r in group)/expected,
                    common_pair_count=group[0]['common_pair_count']))
    summary=[]
    for radius in (0.,2.,5.,10.):
        group=[r for r in pair_rows if r['magnitude']==radius]
        if not group:continue
        b={r['sample_id']:r for r in group if r['method']=='B'};c={r['sample_id']:r for r in group if r['method']=='C'}
        if set(b)!=set(c):raise ValueError('Unpaired B/C population')
        summary.append(dict(magnitude=radius,evaluable_pairs=len(b),planned_pairs=len(all_sample_ids),
            mean_error_px={method:float(np.mean([r['mean_error_px'] for r in group if r['method']==method])) for method in ('A','B','C')},
            paired_C_minus_B_px=float(np.mean([c[key]['mean_error_px']-b[key]['mean_error_px'] for key in b])),
            multiple_common_pairs=sum(b[key]['common_pair_count']>=2 for key in b),
            change_fractions={method:{name:float(np.mean([r[name+'_fraction'] for r in group if r['method']==method]))
                             for name in ('improved','worsened','unchanged')} for method in ('A','B','C')},
            strata={name:dict(pairs=len(keys),paired_C_minus_B_px=float(np.mean([c[key]['mean_error_px']-b[key]['mean_error_px'] for key in keys])) if keys else None)
                    for name,keys in [('single_common_pair',[key for key in b if b[key]['common_pair_count']==1]),
                                      ('multiple_common_pairs',[key for key in b if b[key]['common_pair_count']>=2])]}))
    return pair_rows,summary
