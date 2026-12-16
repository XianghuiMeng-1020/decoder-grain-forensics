"""Download only the twelve pre-registered VISION native video candidates."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEVICES={
  'D01':'D01_Samsung_GalaxyS3Mini',
  'D02':'D02_Apple_iPhone4s',
  'D04':'D04_LG_D290',
  'D06':'D06_Apple_iPhone6',
  'D07':'D07_Lenovo_P70A',
  'D08':'D08_Samsung_GalaxyTab3',
}
FILES={
  'D01':(('flat','D01_V_flat_still_0001.mp4',110894286),('outdoor','D01_V_outdoor_move_0001.mp4',105683053)),
  'D02':(('flat','D02_V_flat_still_0001.mov',192233694),('outdoor','D02_V_outdoor_move_0001.mov',147168886)),
  'D04':(('flat','D04_V_flat_still_0001.mp4',28267832),('outdoor','D04_V_outdoor_move_0001.mp4',28588968)),
  'D06':(('flat','D06_V_flat_still_0001.mov',147443186),('outdoor','D06_V_outdoor_move_0001.mov',151028351)),
  'D07':(('flat','D07_V_flat_still_0001.3gp',73105709),('outdoor','D07_V_outdoor_move_0001.3gp',81031761)),
  'D08':(('flat','D08_V_flat_still_0001.mp4',98046897),('outdoor','D08_V_outdoor_move_0001.mp4',98471377)),
}
BASE='https://lesc.dinfo.unifi.it/VISION/dataset'
# Content hashes of the six flat recordings already registered from the official files.
EXPECTED_SHA256={
 'D01_V_flat_still_0001.mp4':'4599c392d4343b59d298f313bc5b2bf538561bd658f3c42a54854a9a8426b139',
 'D02_V_flat_still_0001.mov':'514e367b91282bc34df4e0c12f3bd42f3afe87a9d8bab3350f1178a265ea53d3',
 'D04_V_flat_still_0001.mp4':'49087b191b9e0494ba5da321cdfcf0062e0c4d7b87615d317084892e0b0a899e',
 'D06_V_flat_still_0001.mov':'e0745aad83ba3b6cee24a7d97f9cc7eb21bf4921c1b875418af62351b5a2f2f6',
 'D07_V_flat_still_0001.3gp':'1ea4e197883345785dac1096dd4cbb526798b3fd3b8f2380125bf91892d28bff',
 'D08_V_flat_still_0001.mp4':'5181e265473866b7278f2a0fc07a3b0b62223c0c381fdbea830c17441f871ff0',
}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def accept(target,device,category,name,url,status):
    actual=digest(target)
    expected=EXPECTED_SHA256.get(name)
    if expected and actual!=expected:
        target.unlink()
        return dict(device=device,category=category,filename=name,url=url,bytes=0,
                    sha256=actual,expected_sha256=expected,status='checksum_mismatch')
    return dict(device=device,category=category,filename=name,url=url,bytes=target.stat().st_size,
                sha256=actual,status=status)


def get(item):
    device,category,name,size=item
    url=f'{BASE}/{DEVICES[device]}/videos/{category}/{name}'
    target=ROOT/'resources/original'/name
    target.parent.mkdir(parents=True,exist_ok=True)
    log=ROOT/'logs'/f'download_{name}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.stat().st_size==size:
        row=accept(target,device,category,name,url,'existing')
        if row['status']!='checksum_mismatch':
            return row
    with open(log,'a') as f:
        result=subprocess.run(['curl','-fLsS','--http1.1','--retry','3','--connect-timeout','30',
          '--max-time','2400','-C','-','-o',str(target),url],stderr=f)
    actual=target.stat().st_size if target.exists() else 0
    if result.returncode or actual!=size:
        return dict(device=device,category=category,filename=name,url=url,
                    expected=size,actual=actual,status='failed',exit_code=result.returncode)
    return accept(target,device,category,name,url,'downloaded')


def registered_tasks():
    return [(d,*x) for d,xs in FILES.items() for x in xs]


def main():
    tasks=registered_tasks()
    with ThreadPoolExecutor(max_workers=4) as ex:
        fs=[ex.submit(get,x) for x in tasks]
        rows=[]
        for f in as_completed(fs):
            x=f.result();rows.append(x)
            print('DOWNLOAD',x['device'],x['category'],x['status'],x.get('bytes',x.get('actual')),flush=True)
    (ROOT/'logs/download_results.json').write_text(json.dumps(sorted(rows,key=lambda x:(x['device'],x['category'])),indent=2)+'\n')
    bad=[x for x in rows if x['status'] not in ('existing','downloaded')]
    if bad:
        raise SystemExit(f'{len(bad)} VISION downloads failed checksum or size checks')


if __name__=='__main__':main()
