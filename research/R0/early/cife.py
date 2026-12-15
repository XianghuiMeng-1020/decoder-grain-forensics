"""AV1 paired-decoder acquisition and linear residual evidence utilities."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1]
W,H=320,240
N=16
PLANE=W*H
FRAME_BYTES=PLANE*3//2


def digest(b):return hashlib.sha256(b).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def ffmpeg_version():
    return subprocess.check_output(['ffmpeg','-hide_banner','-version'],text=True)


def raw_yuv_from_luma(luma):
    assert luma.ndim==3 and luma.shape[1:]==(H,W) and luma.dtype==np.uint8
    uv=bytes([128])*(PLANE//4)
    return b''.join(frame.tobytes()+uv+uv for frame in luma)


def encode(raw,dest,grain):
    """One independent encoder invocation; normal GOP, identical fixed settings."""
    assert grain in (0,8) and len(raw)==N*FRAME_BYTES
    dest.parent.mkdir(parents=True,exist_ok=True)
    svt=f'film-grain={grain}' if not grain else 'film-grain=8:film-grain-denoise=1'
    cmd=['ffmpeg','-hide_banner','-f','rawvideo','-pixel_format','yuv420p',
       '-video_size',f'{W}x{H}','-framerate','15','-i','pipe:0','-an',
       '-c:v','libsvtav1','-preset','6','-crf','28','-threads','1',
       '-svtav1-params',svt,'-pix_fmt','yuv420p','-y',str(dest)]
    p=subprocess.run(cmd,input=raw,capture_output=True,timeout=240)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-2000:])
    return cmd,p.stderr.decode(errors='replace')


def probe(path):
    cmd=['ffprobe','-v','error','-select_streams','v:0',
      '-show_entries','stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames',
      '-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)]
    p=subprocess.run(cmd,capture_output=True,check=True,timeout=40)
    x=json.loads(p.stdout)
    return x


def decode(path,filmgrain):
    assert filmgrain in (0,1)
    # Decoder flag appears before -i; paired calls read identical bitstream bytes.
    cmd=['ffmpeg','-hide_banner','-v','error','-c:v','libdav1d',
      '-filmgrain',str(filmgrain),'-i',str(path),'-f','rawvideo',
      '-pix_fmt','yuv420p','pipe:1']
    p=subprocess.run(cmd,capture_output=True,timeout=120)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-1000:])
    assert len(p.stdout)==N*FRAME_BYTES,(len(p.stdout),path)
    flat=np.frombuffer(p.stdout,dtype=np.uint8).reshape(N,FRAME_BYTES)
    luma=flat[:,:PLANE].reshape(N,H,W).copy()
    return luma,cmd,digest(p.stdout)


def verify_pts(meta):
    stream=meta['streams'][0]
    assert stream['codec_name']=='av1'
    assert (stream['width'],stream['height'])==(W,H)
    assert stream['pix_fmt']=='yuv420p' and stream['avg_frame_rate']=='15/1'
    pts=[float(x['best_effort_timestamp_time']) for x in meta['frames']]
    assert len(pts)==N and all(abs(t-j/15)<1e-5 for j,t in enumerate(pts))
    return pts


def highpass(x):
    a=np.asarray(x,dtype=np.float64)
    return a-gaussian_filter(a,sigma=1.2,mode='reflect',truncate=4.0)


def support(a):return a[8:-8,8:-8]


def cov(x,y):
    xx=np.asarray(x,dtype=np.float64).ravel();yy=np.asarray(y,dtype=np.float64).ravel()
    return float(np.mean((xx-xx.mean())*(yy-yy.mean())))


def corr(x,y):
    xx=np.asarray(x,dtype=np.float64);yy=np.asarray(y,dtype=np.float64)
    den=float(xx.std()*yy.std())
    return cov(xx,yy)/den if den>0 else None


def decompose(off_a,grain_a,off_b,grain_b):
    """Return four exact covariance terms and common-denominator contributions."""
    on_a=off_a+grain_a;on_b=off_b+grain_b
    parts=dict(off_off=cov(off_a,off_b),off_grain=cov(off_a,grain_b),
      grain_off=cov(grain_a,off_b),grain_grain=cov(grain_a,grain_b))
    den=float(on_a.std()*on_b.std())
    total=cov(on_a,on_b)
    assert abs(sum(parts.values())-total)<max(1e-10,abs(total)*1e-10)
    normalized={k:(v/den if den>0 else None) for k,v in parts.items()}
    normalized_total=sum(x for x in normalized.values() if x is not None) if den>0 else None
    r=corr(on_a,on_b)
    if r is not None:assert abs(normalized_total-r)<1e-11
    return dict(covariances=parts,normalized=normalized,on_covariance=total,
                on_correlation=r,normalization_denominator=den,
                maximum_additivity_error=abs(sum(parts.values())-total))


def residuals(base,on):
    assert base.shape==on.shape==(N,H,W)
    grain=on.astype(np.int16)-base.astype(np.int16)
    result=[]
    for j in range(N):
        off=support(highpass(base[j]))
        onr=support(highpass(on[j]))
        gr=support(highpass(grain[j]))
        err=float(np.max(np.abs(onr-off-gr)))
        result.append(dict(off=off,on=onr,grain=gr,error=err,
                           grain_energy=float(np.mean(gr**2)),
                           off_energy=float(np.mean(off**2)),
                           on_energy=float(np.mean(onr**2)),
                           raw_grain_energy=float(np.mean(grain[j].astype(float)**2))))
    assert np.array_equal(base.astype(np.int16)+grain,on.astype(np.int16))
    return grain,result
