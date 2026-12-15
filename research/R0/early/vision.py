"""Registration and geometry-preserving extraction of the twelve VISION sources."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from cife import FRAME_BYTES, H, N, ROOT, W, sha
sys.path.insert(0,str(ROOT/'scripts'))
from download_sources import BASE, DEVICES, FILES


def cohort():
    """All decisions are fixed before inspecting codec outcomes."""
    return [(d, cat, name, size) for d, entries in FILES.items()
            for cat, name, size in entries]


def registered_urls():
    official = set((ROOT/'resources/VISION_files.txt').read_text().splitlines())
    candidates = {}
    for url in official:
        for device, directory in DEVICES.items():
            for category in ('flat','outdoor'):
                prefix = f'{BASE}/{directory}/videos/{category}/'
                if url.startswith(prefix):
                    name = url.removeprefix(prefix)
                    if (category == 'flat' and '_V_flat_still_' in name) or (
                        category == 'outdoor' and '_V_outdoor_' in name):
                        candidates.setdefault((device,category),[]).append(name)
    for device,category,name,size in cohort():
        url=f'{BASE}/{DEVICES[device]}/videos/{category}/{name}'
        assert url in official, url
        assert name==sorted(candidates[(device,category)])[0],(device,category,name)
        assert device in ('D01','D02','D04','D06','D07','D08')
        assert name not in ('D03_V_flat_still_0002.mp4','D19_V_flat_move_0002.mp4')
        yield dict(device=device,split='development' if device in ('D01','D02') else 'heldout',
                   category=category,filename=name,expected_bytes=size,url=url,
                   official_manifest_sha256=sha(ROOT/'resources/VISION_files.txt'))


def source_probe(path):
    cmd=['ffprobe','-v','error','-select_streams','v:0',
         '-show_entries','stream=index,codec_name,width,height,pix_fmt,color_range,avg_frame_rate,nb_frames,duration:stream_tags=rotate:stream_side_data=rotation:frame=best_effort_timestamp_time',
         '-of','json',str(path)]
    p=subprocess.run(cmd,capture_output=True,timeout=90)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-1500:])
    meta=json.loads(p.stdout)
    assert meta['streams'] and len(meta.get('frames',[]))>=32
    stream=meta['streams'][0]
    rotations=[int(round(float(stream.get('tags',{}).get('rotate',0))))]
    rotations += [int(round(float(x['rotation']))) for x in stream.get('side_data_list',[]) if 'rotation' in x]
    rotation=rotations[-1]
    width,height=int(stream['width']),int(stream['height'])
    shown=(height,width) if rotation % 180 else (width,height)
    assert shown[0]>=W and shown[1]>=H,(path,shown)
    x=((shown[0]-W)//2)//2*2
    y=((shown[1]-H)//2)//2*2
    pts=[x.get('best_effort_timestamp_time') for x in meta['frames'][16:32]]
    assert len(pts)==N and all(x is not None for x in pts)
    return dict(metadata=stream,rotation_degrees=rotation,display_width=shown[0],
                display_height=shown[1],crop_x=x,crop_y=y,original_frame_indices=list(range(16,32)),
                original_frame_pts=pts,ffprobe_command=cmd)


def extract(path,geometry):
    filt=f"select='between(n,16,31)',crop={W}:{H}:{geometry['crop_x']}:{geometry['crop_y']},format=yuv420p"
    cmd=['ffmpeg','-hide_banner','-v','error','-autorotate','-i',str(path),'-map','0:v:0',
         '-vf',filt,'-vsync','0','-frames:v',str(N),'-an',
         '-f','rawvideo','-pix_fmt','yuv420p','pipe:1']
    p=subprocess.run(cmd,capture_output=True,timeout=180)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-2000:])
    assert len(p.stdout)==N*FRAME_BYTES,(path,len(p.stdout))
    return p.stdout,cmd


def prepare(row):
    path=ROOT/'resources/original'/row['filename']
    assert path.exists(),f'Missing original source: {path}'
    assert path.stat().st_size==row['expected_bytes'],(path,path.stat().st_size,row['expected_bytes'])
    geo=source_probe(path)
    assert geo['metadata']['codec_name'] not in (None,'unknown')
    raw,cmd=extract(path,geo)
    target=ROOT/'resources/canonical'/f"{row['device']}_{row['category']}.yuv"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(raw)
    fingerprints=[hashlib.sha256(raw[t*FRAME_BYTES:(t+1)*FRAME_BYTES]).hexdigest() for t in range(N)]
    return dict(**row,actual_bytes=path.stat().st_size,source_sha256=sha(path),
                canonical_sha256=sha(target),canonical_frame_sha256=fingerprints,
                extraction_command=cmd,**geo)
