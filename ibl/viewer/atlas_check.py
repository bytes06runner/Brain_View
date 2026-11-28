"""Test desktop/mobile atlas interactions and each recording against original spikes."""
from pathlib import Path
import h5py
import numpy as np
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
with sync_playwright() as api:
    browser=api.chromium.launch(channel='chrome',headless=True)
    tab=browser.new_page(viewport={'width':1380,'height':900},device_scale_factor=1)
    errors=[]
    tab.on('pageerror',lambda e:errors.append(str(e)))
    tab.goto((here/'index.html').as_uri())
    for i in range(tab.locator('#session option').count()):
        tab.select_option('#session',index=i)
        tab.select_option('#trial',index=1)
        eid,onset,n=tab.evaluate('[S.session,trials[ti].onset,S.ids.length]')
        with h5py.File(here.parents[1]/'data/ibl'/(eid+'.h5')) as f:
            spikes=f['spikes/timestamps'][:]
            a,b=np.searchsorted(spikes,[onset-1,onset])
            ix=f['spikes/unit_index'][a:b]
            times=np.rint((spikes[a:b]-onset+1)*1e6).astype(int)
            assert np.array_equal(tab.evaluate('Array.from(trials[ti].t)'),times)
            assert np.array_equal(tab.evaluate('Array.from(trials[ti].u)'),ix)
            tab.select_option('#unit',index=n-1)
            assert tab.locator('#details').inner_text().startswith(str((ix==n-1).sum())+' spikes')
    tab.select_option('#session',index=0)
    p=tab.evaluate('projected[projected.length-1].p')
    tab.locator('#brain').click(position={'x':p[0],'y':p[1]})
    assert tab.evaluate('unit')!=0
    tab.locator('#brain').press('ArrowRight')
    tab.click('#plus')
    tab.click('#reset')
    tab.click('#play')
    tab.wait_for_function("Number(document.querySelector('#seek').value)===1000 && !frame")
    import csv
    with tab.expect_download() as download:
        tab.click('#export')
    with open(download.value.path()) as exported:
        rows=list(csv.DictReader(exported))
    assert len(rows)==tab.evaluate('trials.reduce((n,t)=>n+t.u.reduce((m,i)=>m+(i===unit),0),0)')
    assert all(r['unit_id']==tab.evaluate('S.ids[unit]') for r in rows[:1])
    tab.locator('summary').first.click()
    assert tab.locator('#findings tbody tr').count()==3
    tab.locator('summary').first.click()
    tab.screenshot(path=str(here/'atlas-preview.png'),full_page=True)
    tab.set_viewport_size({'width':390,'height':844})
    assert tab.evaluate('document.documentElement.scrollWidth<=innerWidth')
    tab.click('a[href="analysis.html"] >> nth=0')
    assert 'Warning performance' in tab.locator('body').inner_text()
    assert not errors,errors
    print('All atlas recordings matched raw spikes. Site picking, rotation, replay, mobile layout and evidence navigation passed.')
