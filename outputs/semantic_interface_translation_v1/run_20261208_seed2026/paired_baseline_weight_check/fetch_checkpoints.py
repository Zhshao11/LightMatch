"""Download only the two authorized paired baseline checkpoints. No model execution."""
import argparse, concurrent.futures, hashlib, json, os, time, urllib.parse, urllib.request
from html.parser import HTMLParser
from pathlib import Path
ITEMS = (
    ('sar', '1Myd8b2KVFRuYVPyjB6EAv70OsNmjtgB9', 'SAR_Pesudo_u-efficientnet-b4_s0_CELoss.pth', 82054400),
    ('optical', '1j6Os_c4RmiJlJd6EsPTGhJizVlfLeiZv', 'u-efficientnet-b4_s0_CELoss_pretrained.pth', 82046841),
)
class Form(HTMLParser):
    def __init__(self): super().__init__(); self.fields = {}; self.action = None
    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == 'form': self.action = d.get('action')
        if tag == 'input' and d.get('type') == 'hidden': self.fields[d['name']] = d['value']
def download(item, dest):
    side, drive_id, name, expected = item
    target = dest / name
    if target.exists() or target.with_suffix('.pth.part').exists(): raise FileExistsError(target)
    rec = dict(side=side, drive_id=drive_id, filename=name, expected_page_bytes=expected,
               source_view='https://drive.google.com/file/d/' + drive_id + '/view',
               started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               access='anonymous public download; no login or credentials', weights_license='UNKNOWN', status='STARTED')
    try:
        url = 'https://drive.google.com/uc?' + urllib.parse.urlencode(dict(export='download', id=drive_id))
        for attempt in range(2):
            r = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'}), timeout=60)
            first = r.read(8192)
            if first.lstrip().lower().startswith((b'<!doctype html', b'<html')):
                raw = first + r.read(1000000); r.close()
                if attempt or b'uc-warning' not in raw: raise RuntimeError('HTML access/error page; no checkpoint')
                form = Form(); form.feed(raw.decode())
                if form.action != 'https://drive.usercontent.google.com/download' or form.fields.get('id') != drive_id or form.fields.get('confirm') != 't':
                    raise RuntimeError('Unexpected confirmation page; stop')
                rec['public_download_confirmation'] = True
                url = form.action + '?' + urllib.parse.urlencode(form.fields)
                continue
            if not first.startswith((b'PK\x03\x04', b'\x80')): raise RuntimeError('Not a torch archive/pickle stream')
            rec['final_url_host'] = urllib.parse.urlparse(r.url).netloc
            rec['content_type'] = r.headers.get('Content-Type')
            h = hashlib.sha256(); size = 0
            part = target.with_suffix('.pth.part')
            with part.open('xb') as f:
                chunk = first
                while chunk:
                    size += len(chunk)
                    if size > 110_000_000: raise RuntimeError('Size limit exceeded')
                    f.write(chunk); h.update(chunk); chunk = r.read(1024*1024)
                f.flush(); os.fsync(f.fileno())
            r.close()
            rec.update(bytes=size, sha256=h.hexdigest(), magic_hex=first[:8].hex())
            if size != expected: raise RuntimeError('Downloaded size differs from published page metadata; stop')
            part.rename(target)
            rec.update(status='DOWNLOADED', storage_path=str(target.resolve()))
            break
        else: raise RuntimeError('No checkpoint response')
    except Exception as e:
        rec.update(status='FAILED', error=repr(e))
    rec['completed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (dest / (side + '_download_receipt.json')).write_text(json.dumps(rec, indent=2) + '\n')
    return rec
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--dest', required=True); a.add_argument('--commit', required=True); args = a.parse_args()
    dest = Path(args.dest); dest.mkdir(parents=True, exist_ok=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex: records = list(ex.map(lambda i: download(i, dest), ITEMS))
    result = dict(execution_commit=args.commit, records=records, checkpoint_download_attempts=2,
                  real_image_reads=0, teacher_forwards=0, parameter_updates=0)
    (dest/'download_receipts.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    if any(r['status'] != 'DOWNLOADED' for r in records): raise SystemExit(1)
