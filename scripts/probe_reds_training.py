"""Check official REDS archive sizes and byte-range support without downloading archives."""
import json,urllib.request

if __name__=='__main__':
    results=[]
    for name in ['train_sharp.zip','train_sharp_bicubic.zip']:
        url='https://huggingface.co/datasets/snah/REDS/resolve/main/'+name
        req=urllib.request.Request(url,headers={'Range':'bytes=0-63','User-Agent':'VSR-course-research'})
        try:
            with urllib.request.urlopen(req,timeout=45) as response:
                head=response.read(64)
                results.append({'file':name,'status':response.status,'content_range':response.headers.get('Content-Range'),
                                'content_length':response.headers.get('Content-Length'),'zip_magic':head[:4].hex()})
        except Exception as error:results.append({'file':name,'error':type(error).__name__+': '+str(error)})
    print(json.dumps(results),flush=True)
