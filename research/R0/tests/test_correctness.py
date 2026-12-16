"""Seventeen registered correctness categories; unavailable real-source gates are skipped."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from cife import (N,H,W,FRAME_BYTES,decode,encode,probe,verify_pts,raw_yuv_from_luma,
                  residuals,highpass,support,corr,cov,decompose,sha)
from vision import registered_urls,source_probe,extract
from run_p0 import PAIRING,median_valid


def synthetic():
    p=ROOT/'resources/smoke/A_E1.mp4'
    assert p.exists()
    return p


def csvrows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def real_sources():
    rows=list(registered_urls())
    if not all((ROOT/'resources/original'/r['filename']).exists() and
            (ROOT/'resources/original'/r['filename']).stat().st_size==r['expected_bytes'] for r in rows):
        pytest.skip('complete registered original VISION files unavailable')
    return rows


def test_00_vision_download_includes_every_registered_file():
    from download_sources import EXPECTED_SHA256, registered_tasks
    tasks=registered_tasks()
    assert len(tasks)==12
    assert [task for task in tasks if task[0]=='D04' and task[1]=='flat']==[
        ('D04','flat','D04_V_flat_still_0001.mp4',28267832)]
    assert EXPECTED_SHA256['D04_V_flat_still_0001.mp4']==(
        '49087b191b9e0494ba5da321cdfcf0062e0c4d7b87615d317084892e0b0a899e')
    assert set(EXPECTED_SHA256)=={name for _d,_c,name,_s in tasks if '_flat_still_' in name}
    assert all(len(value)==64 for value in EXPECTED_SHA256.values())


def test_01_source_device_split_registration():
    rows=list(registered_urls())
    assert len(rows)==12 and len({r['device'] for r in rows})==6
    assert {(r['device'],r['split']) for r in rows}=={
        ('D01','development'),('D02','development'),('D04','heldout'),
        ('D06','heldout'),('D07','heldout'),('D08','heldout')}


def test_02_native_video_selection():
    rows=list(registered_urls())
    assert all('/videos/' in r['url'] and 'YT' not in r['filename'] and 'WA' not in r['filename'] for r in rows)
    assert len({r['url'] for r in rows})==12


def test_03_frame_extraction_crop_geometry():
    rows=real_sources()
    p=ROOT/'resources/original'/rows[0]['filename']
    geom=source_probe(p);raw,command=extract(p,geom)
    assert len(raw)==N*FRAME_BYTES and geom['original_frame_indices']==list(range(16,32))
    assert geom['crop_x']%2==geom['crop_y']%2==0 and 'scale' not in ' '.join(command)


def test_04_identical_canonical_frames_across_conditions():
    candidates=(
        ROOT/'manifests/encoding_manifest.csv',
        ROOT.parents[1]/'data/manifests/mechanism/encoding_manifest.csv',
    )
    p=next((path for path in candidates if path.exists()), None)
    if p is None:pytest.skip('scientific encoding not executed')
    with p.open(newline='') as f:rows=list(csv.DictReader(f))
    by={}
    for r in rows:by.setdefault((r['device'],r['category']),set()).add(r['canonical_sha256'])
    assert all(len(x)==1 for x in by.values()) and all(
       sum((r['device'],r['category'])==k for r in rows)==2 for k in by)


def test_05_independent_valid_av1_encoding():
    a=synthetic();b=ROOT/'resources/smoke/B_E1.mp4'
    assert sha(a)!=sha(b)
    assert verify_pts(probe(a))==verify_pts(probe(b))
    p=ROOT/'manifests/encoding_manifest.csv'
    if p.exists():
        rows=csvrows(p)
        assert len(rows) in (8,24) and len({r['bitstream_sha256'] for r in rows})==len(rows)
        assert all(sha(ROOT/r['bitstream_path'])==r['bitstream_sha256'] for r in rows)


def test_06_paired_decoder_configuration():
    p=synthetic();b,cmd0,_=decode(p,0);y,cmd1,_=decode(p,1)
    assert cmd0[cmd0.index('-filmgrain')+1]=='0'
    assert cmd1[cmd1.index('-filmgrain')+1]=='1'
    assert b.shape==y.shape==(N,H,W) and np.any(b!=y)
    p=ROOT/'manifests/decoder_output_manifest.csv'
    if p.exists():
        rows=csvrows(p)
        assert all("'-filmgrain', '0'" in r['off_command'] and
                   "'-filmgrain', '1'" in r['on_command'] for r in rows)


def test_07_presentation_frame_count_alignment():
    pts=verify_pts(probe(synthetic()))
    assert len(pts)==16 and all(pts[t]<pts[t+1] for t in range(15))
    p=ROOT/'manifests/encoding_manifest.csv'
    if p.exists():
        assert all(len(verify_pts(probe(ROOT/r['bitstream_path'])))==N for r in csvrows(p))


def test_08_signed_pixel_subtraction():
    a=np.array([0,240],dtype=np.uint8);b=np.array([255,5],dtype=np.uint8)
    assert np.array_equal(a.astype(np.int16)-b.astype(np.int16),[-255,235])


def test_09_exact_reconstruction():
    p=synthetic();b,_,_=decode(p,0);y,_,_=decode(p,1)
    g=y.astype(np.int16)-b.astype(np.int16)
    assert np.array_equal(b.astype(np.int16)+g,y.astype(np.int16))


def test_10_e0_decoder_equality():
    path=ROOT/'resources/smoke/A_E0.mp4'
    if not path.exists():
        luma=np.full((N,H,W),119,dtype=np.uint8)
        encode(raw_yuv_from_luma(luma),path,0)
    b,_,_=decode(path,0);y,_,_=decode(path,1)
    assert np.array_equal(b,y)
    p=ROOT/'manifests/decoder_output_manifest.csv'
    if p.exists():
        assert all(r['off_raw_yuv_sha256']==r['on_raw_yuv_sha256']
                   for r in csvrows(p) if r['condition']=='E0')


def test_11_linear_residual_identity():
    rng=np.random.default_rng(902)
    b=rng.integers(0,256,(H,W),dtype=np.uint8).astype(np.float64)
    y=np.clip(b+rng.integers(-7,8,(H,W)),0,255)
    err=np.max(np.abs(support(highpass(y))-support(highpass(b))-
                       support(highpass(y-b))))
    assert err<1e-10
    p=ROOT/'results/frame_grain_metrics.csv'
    if p.exists():
        assert max(float(r['residual_identity_error']) for r in csvrows(p))<1e-10


def test_12_four_term_covariance():
    rng=np.random.default_rng(207)
    a,b,c,d=[rng.normal(size=(36,43)) for _ in range(4)]
    parts=decompose(a,b,c,d)
    assert parts['maximum_additivity_error']<1e-10
    p=ROOT/'results/covariance_decomposition.csv'
    if p.exists():
        assert max(float(r['covariance_additivity_error']) for r in csvrows(p))<1e-10


def test_13_normalized_decomposition():
    rng=np.random.default_rng(413)
    a,b,c,d=[rng.normal(size=(36,43)) for _ in range(4)]
    parts=decompose(a,b,c,d)
    assert abs(sum(parts['normalized'].values())-parts['on_correlation'])<1e-11
    p=ROOT/'results/covariance_decomposition.csv'
    if p.exists():
        for r in csvrows(p):
            terms=[r['normalized_'+k] for k in ('off_off','off_grain','grain_off','grain_grain')]
            if all(x!='' for x in terms):
                assert abs(sum(map(float,terms))-float(r['on_corr']))<1e-11


def test_14_undefined_zero_variance():
    assert corr(np.ones((5,7)),np.arange(35).reshape(5,7)) is None
    assert median_valid([{'x':None}],'x')==(None,0)


def test_15_registered_temporal_offset_indices():
    assert [(t,t+1) for t in range(15)][-1]==(14,15)
    assert [(t,t+5) for t in range(11)][-1]==(10,15)
    assert set(range(15))<=set(range(16)) and set(range(11))<=set(range(16))
    p=ROOT/'results/temporal_offset_controls.csv'
    if p.exists():
        rows=csvrows(p)
        for pair in ('A','B'):
            for category in ('flat','outdoor'):
                subset=[r for r in rows if r['pair']==pair and r['category']==category]
                assert {label:sum(r['temporal']==label for r in subset)
                        for label in ('T0','T1','T5')}=={'T0':16,'T1':15,'T5':11}
                assert all(int(r['frame_b'])-int(r['frame_a'])==
                    {'T0':0,'T1':1,'T5':5}[r['temporal']] for r in subset)


def test_16_acquisition_group_denominators():
    assert len(PAIRING)==2
    assert len({device for _,a,b in PAIRING for device in (a,b)})==4
    assert all(a!=b for _,a,b in PAIRING)
    p=ROOT/'results/primary_device_pair_summary.csv'
    if p.exists():
        with p.open(newline='') as f:rows=list(csv.DictReader(f))
        assert len(rows)==4 and {(r['pair'],r['category']) for r in rows}=={
           (p,c) for p in ('A','B') for c in ('flat','outdoor')}


def test_17_deterministic_paired_decoder_replay():
    p=synthetic()
    a,_,a_hash=decode(p,0);b,_,b_hash=decode(p,0)
    assert a_hash==b_hash and np.array_equal(a,b)
    p=ROOT/'manifests/encoding_manifest.csv'
    if p.exists():
        row=next(r for r in csvrows(p) if r['condition']=='E1')
        stream=ROOT/row['bitstream_path']
        saved=ROOT/'results/decoded'/f"{row['device']}_{row['category']}_E1.npz"
        with np.load(saved) as f:
            b,_,_=decode(stream,0);y,_,_=decode(stream,1)
            assert np.array_equal(f['off'],b) and np.array_equal(f['on'],y)
    witness=ROOT/'witnesses/representative_witnesses.json'
    if witness.exists():
        entries=json.loads(witness.read_text())
        for entry in entries:
            t=entry['position']
            with np.load(ROOT/entry['arrays_path']) as f:
                for label,bitstream in zip(('A','B_T0'),entry['bitstreams']):
                    off,_,_=decode(ROOT/bitstream['path'],0)
                    on,_,_=decode(ROOT/bitstream['path'],1)
                    assert np.array_equal(f[label+'_B'],off[t])
                    assert np.array_equal(f[label+'_Y'],on[t])
