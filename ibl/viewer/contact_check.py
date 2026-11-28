"""Verify the offline EM view and sampled AP traces against their source coordinates and records."""
from pathlib import Path
import hashlib, json
import h5py
import numpy as np
from playwright.sync_api import sync_playwright

here=Path(__file__).resolve().parent
cell=json.loads((here/'cell-data.js').read_text().removeprefix('const CELL=').removesuffix(';'))
source=here.parents[1]/'data/microns'/cell['source'].rsplit('/',1)[-1]
assert hashlib.sha256(source.read_bytes()).hexdigest()==cell['sha256']
with h5py.File(source) as f:
    np.testing.assert_array_equal(cell['edges'],f['skeleton/edges'][:])
    np.testing.assert_array_equal(cell['vertices'],f['skeleton/vertices'][:])
    contacts={(r[1],r[0]):r for r in cell['contacts']}
    expected=0
    for kind,side,other in [('input','post','pre'),('output','pre','post')]:
        raw=json.loads(f[f'annotations/{side}_syn/data'][()])
        expected+=len(raw['id'])
        for index,key in raw['id'].items():
            r=contacts[kind,str(key)]
            assert r[2]==str(raw[other+'_pt_root_id'][index])
            for j, point in enumerate(['ctr','pre','post'],3):
                np.testing.assert_array_equal(r[j],np.array(raw[point+'_pt_position'][index])*f.attrs['voxel_resolution'].ravel())
    assert expected==len(contacts)==len(cell['contacts'])
partner=cell['partner']
with h5py.File(source.parent/partner['source'].rsplit('/',1)[1]) as f:
    np.testing.assert_array_equal(f['skeleton/vertices'][:],partner['vertices'])
    np.testing.assert_array_equal(f['skeleton/edges'][:],partner['edges'])
    matching=set()
    for side,other,kind in [('pre','post','input'),('post','pre','output')]:
        table=json.loads(f['annotations/'+side+'_syn/data'][()])
        for i,rid in table[other+'_pt_root_id'].items():
            if str(rid)==cell['cell']:
                ident=str(table['id'][i])
                assert contacts[kind,ident][2]==partner['cell']
                matching.add(ident)
    assert matching==set(partner['shared'])
with sync_playwright() as api:
    browser=api.chromium.launch(channel='chrome',headless=True)
    tab=browser.new_page(viewport={'width':1330,'height':880})
    errors=[]
    tab.on('pageerror',lambda e:errors.append(str(e)))
    tab.goto((here/'cell.html').as_uri())
    assert tab.locator('#contact option').count()==len(cell['partner']['shared'])+1
    tab.screenshot(path=str(here/'pair-preview.png'),full_page=True)
    tab.uncheck('#pair')
    tab.select_option('#contact',index=1)
    assert cell['contacts'][0][0] in tab.locator('#contactInfo').inner_text()
    tab.click('#focus');tab.click('#reset')
    tab.locator('#cell').press('ArrowRight')
    tab.screenshot(path=str(here/'cell-preview.png'),full_page=True)
    tab.uncheck('#input')
    assert tab.locator('#contact option').count()==1+sum(r[1]=='output' for r in cell['contacts'])
    tab.uncheck('#output')
    assert tab.locator('#focus').is_disabled()
    tab.set_viewport_size({'width':390,'height':844})
    assert tab.evaluate('document.documentElement.scrollWidth<=innerWidth')
    tab.click('nav a[href="index.html"]')
    tab.click('#regions');assert tab.locator('#areas').is_hidden()
    tab.click('#regions')
    tab.click('#voltage summary')
    records=json.loads((here.parent/'real/trial_voltage.json').read_text())
    idx=0
    for p in records:
        for t in p['trials']:
            tab.select_option('#traceSelect',str(idx))
            assert tab.evaluate('i=>VOLTAGE[i].adc_counts',idx)==t['trace']['adc_counts']
            assert str(t['trace']['first_sample']) in tab.locator('#traceInfo').inner_text()
            idx+=1
    assert tab.locator('#traceSelect option').count()==idx
    assert not errors, errors
    print(len(cell['edges']),'skeleton edges,',expected,'annotated synapses and',idx,'raw traces verified')
