"""Verify the published artifacts from a clean extraction, using only Python's standard library."""
import hashlib,json,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median
root=Path(__file__).resolve().parents[1]
def read(name):return json.loads((root/'data'/name).read_text(encoding='utf-8'))
manifest=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
seen=set()
for row in manifest:
    h,name=row.split('  ',1)
    f=(root/name).resolve()
    assert f.is_relative_to(root) and name not in seen and f.is_file(),name
    seen.add(name)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,name
assert len(list((root/'data/lhs_cases').glob('case_*.json')))==320
v=[]
for i in range(320):
    row=read(f'lhs_cases/case_{i:04d}.json')
    assert row['index']==i
    t=row['results'];assert set(t)=={'LQR','Oracle24','RawNN','FilteredNN'}
    v.append(1-t['FilteredNN']['tip_rms_m']/t['LQR']['tip_rms_m'])
assert abs(median(v)-read('learning.json')['guarded']['q'][2])<1e-12 and sum(x>0 for x in v)==318
sp=read('spatial.json')['cases']
assert sum(k.startswith('six_') for k in sp)==16
assert round(sp['six_1111']['tip_m']*1e6,2)==12.14 and round(sp['six_1011']['tip_m']*1e6,2)==26.49
band=read('band.json')
for k in ['37','49','65','75']:
    a,b,c=band[k]['30_2500']
    assert max(a,b)<1<c
    for delay in (0,1):
        for kind in (2,4):
            assert not band[k][f'case_{delay}_{kind}']['failure']
assert band['65']['65_5000'][0]>1.2 and read('checks.json')['max_violation']<1e-9
assert abs(read('runs.json')['MLP_exit']['tip_rms_m']*1e6-5.49873)<1e-4
file=root/'manuscript/Thermal_Preview_Control.docx'
with zipfile.ZipFile(file) as z:
    assert z.testzip() is None and 'word/comments.xml' not in z.namelist()
    xml=ET.fromstring(z.read('word/document.xml'))
    def count(k):return len(xml.findall('.//{*}'+k))
    assert count('oMath')==156 and count('tbl')==8 and count('drawing')==5
    assert all(count(k)==0 for k in ('ins','del','moveFrom','moveTo'))
    assert len([a for a in xml.findall('.//{*}t') if a.text and a.text.strip().strip('()').isdigit() and a.text.startswith('(')])>=38
assert file.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
assert (root/'Thermal_Control_EN.mp4').read_bytes()[4:8]==b'ftyp'
print(f'{len(seen)} files verified. 320 paired cases, 16 factorial cells, 4 plant orders, 156 Office equations, 8 tables and 5 figures.')

