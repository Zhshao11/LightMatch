from common import *
from lightmatch.data.protocol import audit
if __name__=='__main__':
    cfg=setup();result=audit(ROOT)
    result.update(config_identity='verified',execution='preflight_only_no_images_no_optimizer')
    write_json(ROOT/'outputs/foundation_v0/protocol_audit.json',result);print(json.dumps(result,indent=2))
