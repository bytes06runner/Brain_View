"""Check local UI controls, real export and responsive layout in Chromium."""
import csv,json,io,sys,tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
here=Path(__file__).resolve().parent
with sync_playwright() as engine:
    browser=engine.chromium.launch(channel='chrome',headless=True)
    tab=browser.new_page(accept_downloads=True)
    errors=[]
    tab.on("pageerror",lambda e:errors.append(str(e)))
    tab.goto((here/'analysis.html').as_uri())
    tab.get_by_role('button',name='Next',exact=True).click()
    assert '2 /' in tab.locator('.range span').inner_text()
    tab.locator('#filter').select_option('warn')
    assert 'Flagged' in tab.locator('#detail .stats').inner_text()
    tab.locator('#session').select_option(index=1)
    with tab.expect_download() as dl:tab.locator('#download').click()
    lines=list(csv.DictReader(io.StringIO(Path(dl.value.path()).read_text())))
    assert len(lines)==len(set(r['trial'] for r in lines)) and all(r['session']==lines[0]['session'] for r in lines)
    tab.get_by_role('button',name='Warning performance').click()
    assert 'Errors caught' in tab.locator('#content').inner_text()
    tab.get_by_role('button',name='Incident evidence').click()
    prev=tab.locator('#content').inner_text()
    tab.locator('#probe').select_option(index=1)
    assert tab.locator('#content').inner_text()!=prev
    tab.emulate_media(reduced_motion='reduce')
    tab.set_viewport_size({'width':390,'height':844})
    for name in ['Incident evidence','Warning performance','Trial inspector']:
        tab.get_by_role('button',name=name).click()
        assert tab.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors,errors
    print(len(lines),'CSV rows; trial navigation, filters, recording and probe selection, warning counts, reduced-motion mobile views passed.')
    browser.close()
