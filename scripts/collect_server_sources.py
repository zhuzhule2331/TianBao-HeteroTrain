#!/usr/bin/env python3
"""Inventory native source candidates without training, deleting, or uploading anything.
Default: list only. --pack makes a PRIVATE tar.gz, never a Git commit.
"""
import argparse, hashlib, json, os, tarfile, io
from pathlib import Path
from datetime import datetime, timezone

EXT={'.c','.cc','.cpp','.cxx','.cu','.cuh','.h','.hpp','.S'}
SKIP={'.git','.venv','venv','__pycache__','models','checkpoints','datasets','data','raw','corpus','tokenizers','wandb'}
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--pack',type=Path,help='new private archive, must not exist');a.add_argument('--max-file-mib',type=int,default=8);x=a.parse_args()
    root=x.root.resolve(strict=True); candidates=[]; omitted=[]
    for base,dirs,names in os.walk(root,followlinks=False):
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.startswith('ckpt_') and not (Path(base)/d).is_symlink())
        for n in sorted(names):
            p=Path(base)/n
            if p.suffix not in EXT and n not in ('CMakeLists.txt','Makefile'): continue
            if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root): continue
            rel=p.relative_to(root).as_posix(); sz=p.stat().st_size
            if sz>x.max_file_mib*2**20: omitted.append({'path':rel,'reason':'SIZE_LIMIT'});continue
            candidates.append({'path':rel,'size':sz,'sha256':digest(p)})
    inv={'scope':'PRIVATE_SOURCE_CANDIDATES_NOT_APPROVED_FOR_PUBLICATION','time':datetime.now(timezone.utc).isoformat(),'files':candidates,'omitted':omitted}
    print(json.dumps(inv,ensure_ascii=False,indent=2))
    if x.pack:
        target=x.pack.resolve(); target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:
            with tarfile.open(fileobj=f,mode='w:gz') as t:
                for m in candidates:
                    p=root/m['path'];raw=p.read_bytes()
                    if len(raw)!=m['size'] or hashlib.sha256(raw).hexdigest()!=m['sha256']: raise RuntimeError('SOURCE_CHANGED: '+m['path'])
                    ti=tarfile.TarInfo('source/'+m['path']);ti.size=len(raw);ti.mode=0o600;t.addfile(ti,io.BytesIO(raw))
                raw=json.dumps(inv,ensure_ascii=False,indent=2).encode();ti=tarfile.TarInfo('SOURCE_INVENTORY.json');ti.size=len(raw);ti.mode=0o600;t.addfile(ti,io.BytesIO(raw))
        print('PRIVATE_CANDIDATE_ARCHIVE',target,digest(target))
if __name__=='__main__':main()
