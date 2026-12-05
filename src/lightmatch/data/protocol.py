import json,itertools
from pathlib import Path
from lightmatch.identity import canonical,sha256

def audit(root):
    root=Path(root);p=json.loads((root/'protocols/module_v3.json').read_text())
    roles=json.loads((root/'protocols/subsets/subset_plan.json').read_text())['roles']
    groups=json.loads((root/'protocols/subsets/groups.json').read_text())
    members=json.loads((root/'protocols/subsets/membership.json').read_text())
    instances=json.loads((root/'protocols/subsets/evaluation_instances.json').read_text())
    if sha256(root/'protocols/subsets/evaluation_instances.json')!=p['frozen_references']['module_evaluation']['sha256']:raise ValueError('Evaluation instances identity mismatch')
    result={};ids={};parents={};content={}
    for role,rows in roles.items():
        expected=p['module_subsets']['active'][role]
        if len(rows)!=expected['pairs'] or canonical(rows)!=expected['record_canonical_sha256']:raise ValueError('Frozen manifest identity mismatch: '+role)
        ids[role]=set(x['pair_id'] for x in rows)
        if len(ids[role])!=len(rows) or any(x['split']!='train' for x in rows):raise ValueError('Duplicate or wrong parent split')
        if [x['pair_id'] for x in members[role]]!=[x['pair_id'] for x in rows]:raise ValueError('Membership order mismatch')
        parents[role]=set(groups[x['pair_id']] for x in rows)
        if len(parents[role])!=expected['parent_groups'] or any(groups[x['pair_id']]!=x['parent_group'] for x in members[role]):raise ValueError('Parent identity mismatch')
        content[role]={key:set(x[key] for x in rows) for key in ('optical_sha256','sar_sha256')}
        result[role]=dict(count=len(rows),canonical_sha256=canonical(rows),parents=len(parents[role]),within_role_duplicate_content={k:len(rows)-len(v) for k,v in content[role].items()})
        if role!='module_train' and [x['pair_id'] for x in instances['instances'][role]]!=[x['pair_id'] for x in rows]:raise ValueError('Instance order mismatch')
    for a,b in itertools.combinations(roles,2):
        if ids[a]&ids[b] or parents[a]&parents[b] or any(content[a][k]&content[b][k] for k in content[a]):raise ValueError('Cross-role identity/content leakage')
    return dict(roles=result,identity=canonical(roles),scene_independence='unproven; distributed512 parent separation only',images_decoded=0)
