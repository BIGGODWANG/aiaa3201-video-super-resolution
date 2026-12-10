"""Download four small, scene-disjoint Xiph CIF sources for perceptual routing development."""
import concurrent.futures,hashlib,json,urllib.request,argparse
from pathlib import Path

def fetch(name):
    root=Path('data/perceptual_router');root.mkdir(exist_ok=True)
    path=root/(name+'_cif.y4m');url='https://media.xiph.org/video/derf/y4m/'+path.name
    if not path.exists():
        tmp=path.with_suffix('.part')
        with urllib.request.urlopen(url,timeout=60) as response,tmp.open('wb') as stream:
            while block:=response.read(1024*1024):stream.write(block)
        assert tmp.stat().st_size>10000000
        tmp.replace(path)
    with path.open('rb') as stream:header=stream.readline().decode().strip()
    assert header.startswith('YUV4MPEG2') and 'W352' in header and 'H288' in header
    return {'name':name,'path':str(path),'url':url,'bytes':path.stat().st_size,
            'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest(),'header':header}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--names',nargs='+',default=['coastguard','mobile','foreman','container']);args=parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(4) as executor:
        rows=list(executor.map(fetch,args.names))
    manifest=Path('data/perceptual_router/sources.json')
    existing=json.loads(manifest.read_text()) if manifest.exists() else []
    merged={r['name']:r for r in existing};merged.update({r['name']:r for r in rows})
    manifest.write_text(json.dumps(list(merged.values()),indent=2))
    print(json.dumps(rows),flush=True)
