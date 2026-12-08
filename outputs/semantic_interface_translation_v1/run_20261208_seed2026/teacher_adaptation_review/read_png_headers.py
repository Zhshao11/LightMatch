"""Read exactly PNG signature+IHDR+CRC; never decode or read IDAT pixels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import zlib

EXPECTED_MANIFEST='f2247fe7150050dc08dc97f0e339d3f226cb849c225405e558cf9ff6469330e9'
MODES={0:'grayscale',2:'truecolor_RGB_encoding',3:'indexed_palette',4:'grayscale_alpha',6:'truecolor_RGBA_encoding'}


def inspect_header(path):
    with Path(path).open('rb',buffering=0) as f:
        header=f.read(33)
        consumed=f.tell()
    if len(header)!=33 or header[:8]!=b'\x89PNG\r\n\x1a\n':raise ValueError('Invalid PNG header')
    size,kind=struct.unpack('>I4s',header[8:16])
    if size!=13 or kind!=b'IHDR':raise ValueError('Expected PNG IHDR first chunk')
    w,h,bits,color,compression,filtering,interlace=struct.unpack('>IIBBBBB',header[16:29])
    crc=struct.unpack('>I',header[29:33])[0]
    if zlib.crc32(header[12:29])&0xffffffff!=crc:raise ValueError('IHDR CRC mismatch')
    if color not in MODES or not w or not h:raise ValueError('Unsupported PNG IHDR')
    return dict(width=w,height=h,bit_depth=bits,color_type=color,encoding=MODES[color],compression=compression,
                filtering=filtering,interlace=interlace,bytes_read=consumed,header_sha256=hashlib.sha256(header).hexdigest(),
                IDAT_read=False,pixels_decoded=0,unbuffered_IO=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--dataset-root',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    manifest=Path(args.manifest);raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_MANIFEST:raise ValueError('Frozen train30 identity differs')
    selected=json.loads(raw)
    if selected['count']!=30 or selected['role']!='module_train':raise ValueError('Only existing fixed30 permitted')
    output=Path(args.output)
    if output.exists():raise FileExistsError('Do not overwrite a header audit')
    root=Path(args.dataset_root).resolve();records=[]
    for row in selected['samples']:
        if row['split']!='train' or not row['pair_id'].startswith('osdataset/256/train/'):raise PermissionError('Forbidden split')
        relative=Path(row['optical_path']);path=(root/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):raise PermissionError('Path outside dataset root')
        header=inspect_header(path)
        if (header['height'],header['width'])!=(256,256):raise ValueError('Unexpected native dimensions')
        records.append(dict(pair_id=row['pair_id'],modality='optical',role='module_train',relative_path=str(relative),
                            expected_full_file_sha256_from_existing_manifest=row['optical_sha256'],
                            full_file_hash_recomputed=False,**header))
    result=dict(schema='lightmatch.frozen30.optical_png_header_only.v1',manifest_sha256=EXPECTED_MANIFEST,
        reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=records,
        summary=dict(header_files_read=len(records),bytes_read=sum(r['bytes_read'] for r in records),
                     color_types=dict(Counter(str(r['color_type']) for r in records)),
                     bit_depths=dict(Counter(str(r['bit_depth']) for r in records))),
        conclusions=dict(stored_true_color_encoding_count=sum(r['color_type'] in (2,6) for r in records),
                         actual_RGB_channels_differ='NOT_TESTED_NO_PIXEL_DECODE',
                         grayscale_replication_excluded_by_header=False,
                         original_color_information_verified=False),
        counters=dict(real_image_header_files_read=len(records),real_image_pixel_reads=0,IDAT_reads=0,
                      sar_image_files_read=0,development_test_image_files_read=0,teacher_forwards=0,parameter_updates=0))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(summary=result['summary'],conclusions=result['conclusions'],counters=result['counters'])),flush=True)


if __name__=='__main__':main()
