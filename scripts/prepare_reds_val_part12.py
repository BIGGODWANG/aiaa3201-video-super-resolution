"""Read selected official REDS ZIP members over verified HTTP ranges, no full archive download."""
import io,json,zipfile,urllib.request,urllib.parse,hashlib,time,struct,zlib
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT=Path('data/reds_val_part12')


class RemoteZipFile(io.RawIOBase):
    def __init__(self,url,block=4*1024*1024):
        self.url=url;self.pos=0;self.block=block;self.cache=OrderedDict();self.bytes=0
        req=urllib.request.Request(url+'?probe=dense',headers={'Range':'bytes=0-63'})
        with urllib.request.urlopen(req,timeout=60) as response:
            assert response.status==206
            self.size=int(response.headers['Content-Range'].split('/')[-1]);self.resolved=response.geturl()
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else (self.pos+offset if whence==1 else self.size+offset)
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos);parts=[]
        while n>0:
            key=self.pos//self.block
            if key not in self.cache:
                lo=key*self.block;hi=min(self.size-1,lo+self.block-1)
                req=urllib.request.Request(self.resolved,headers={'Range':f'bytes={lo}-{hi}'})
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(req,timeout=60) as response:
                            assert response.status==206
                            actual=response.headers.get('Content-Range','')
                            if not actual.startswith(f'bytes {lo}-{hi}/'):raise ValueError('Incorrect HTTP byte range: '+actual)
                            data=response.read(hi-lo+2)
                            assert len(data)==hi-lo+1
                        break
                    except Exception:
                        if attempt==2:raise
                        time.sleep(1)
                self.cache[key]=data;self.bytes+=len(data)
                while len(self.cache)>8:self.cache.popitem(last=False)
            data=self.cache[key];begin=self.pos%self.block;count=min(n,len(data)-begin)
            parts.append(data[begin:begin+count]);self.pos+=count;n-=count
        return b''.join(parts)


def main():
    ROOT.mkdir(exist_ok=True)
    pool=[f'{i:03d}' for i in range(30)]
    selected=[pool[i] for i in np.linspace(0,len(pool)-1,30,dtype=int)]
    validation=selected;training=[]
    rng=np.random.default_rng(20261222);starts={s:int(rng.integers(7,87)) for s in selected}
    protocol={'train':training,'validation':validation,'excluded_evaluation':[], 'source_split':'official REDS validation; separate namespace from REDS4 training IDs',
        'starts':starts,'frames_per_clip':7,'standard_input_only':True,
        'selection':'all 30 official validation sequences; fixed seed 20261222 selects 7 consecutive frames each; not the full 3000-frame validation set',
        'source':'https://seungjunnah.github.io/Datasets/reds.html','seed':20261222}
    path=ROOT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    path.write_text(json.dumps(protocol,indent=2));records=[]
    for kind,file in [('GT','val_sharp.zip'),('LR','val_sharp_bicubic.zip')]:
        remote=RemoteZipFile('https://huggingface.co/datasets/snah/REDS/resolve/main/'+file)
        def worker(scenes):
            # Each worker owns a seek cursor and archive; immutable source URL/size
            # are shared without sharing mutable zipfile state.
            reader=RemoteZipFile.__new__(RemoteZipFile)
            reader.url=remote.url;reader.resolved=remote.resolved;reader.size=remote.size
            reader.pos=0;reader.block=remote.block;reader.cache=OrderedDict();reader.bytes=0
            output=[]
            with zipfile.ZipFile(reader) as archive:
              members={}
              for info in archive.infolist():
                parts=info.filename.split('/')
                if not info.is_dir() and info.filename.endswith('.png') and len(parts)>=2:
                    scene=parts[-2];frame=parts[-1]
                    if scene in selected:members[scene,frame]=info
              for scene in scenes:
                dest=ROOT/kind/scene;dest.mkdir(parents=True,exist_ok=True)
                for frame in range(starts[scene],starts[scene]+7):
                    name=f'{frame:08d}.png';info=members[scene,name];target=dest/name
                    data=target.read_bytes() if target.exists() else b''
                    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
                        data=archive.read(info)
                        assert data.startswith(b'\x89PNG\r\n\x1a\n')
                        temporary=target.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(target)
                    output.append({'kind':kind,'scene':scene,'frame':frame,'file':str(target),
                        'bytes':len(data),'zip_crc':info.CRC,'sha256':hashlib.sha256(data).hexdigest()})
                print(kind,scene,'verified;',round(reader.bytes/1e6,1),'MB transferred by worker',flush=True)
            return output
        with ThreadPoolExecutor(max_workers=4) as executor:
            for output in executor.map(worker,[selected[i::4] for i in range(4)]):records.extend(output)
    (ROOT/'manifest.json').write_text(json.dumps({'complete':True,'frames_per_kind':210,'records':records},indent=2))


if __name__=='__main__':main()
