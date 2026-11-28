"""Exercise real UI rendering with an in-process FastAPI transport bridge.

This is not a real HTTP navigation/deployment smoke test. Use it when browser
network navigation is restricted. Requires playwright and a Chromium install.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.main import app

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'screenshots'
out.mkdir(parents=True, exist_ok=True)
client = TestClient(app)
static = ROOT / 'app/static'
html = (static / 'index.html').read_text(encoding='utf-8').replace('<link rel="stylesheet" href="/assets/style.css">','<style>'+(static/'style.css').read_text(encoding='utf-8')+'</style>').replace('<script defer src="/assets/app.js"></script>','')


def bridge(path, entries):
    data, files = {}, {}
    for key, value in entries:
        if isinstance(value, dict):
            files[key] = (value['name'], bytes(value['bytes']), 'text/csv')
        else:
            data[key] = value
    response = client.post(path, data=data, files=files)
    return {'status': response.status_code, 'body': response.json()}


with sync_playwright() as p:
    executable = os.environ.get('CHROMIUM_PATH')
    browser = p.chromium.launch(**({'executable_path':executable} if executable else {}), args=['--no-sandbox'])
    page = browser.new_page(viewport={'width':1440,'height':1000}, accept_downloads=True)
    errors = []
    page.on('pageerror',lambda e: errors.append(str(e)))
    page.expose_function('auditBridge', bridge)
    page.set_content(html)
    page.evaluate('''() => { window.fetch=async (path, opts)=>{const entries=[];for(const [k,v] of opts.body.entries()) entries.push([k,v instanceof File ? {name:v.name,bytes:Array.from(new Uint8Array(await v.arrayBuffer()))}:v]);const r=await window.auditBridge(path,entries);return {ok:r.status>=200&&r.status<300,json:async()=>r.body};}; }''')
    page.add_script_tag(content=(static/'app.js').read_text(encoding='utf-8'))
    page.wait_for_selector('.metric-value',timeout=30_000)
    assert page.locator('.metric-value').all_text_contents()==['100.0%','66.1%','-33.9 pp','2']
    page.screenshot(path=str(out/'splitreplay-overview.png'),full_page=True)
    page.evaluate("location.hash = 'constructor'")
    page.wait_for_function("location.hash === '#overview'")
    page.get_by_role('link', name='Skip to main content').focus()
    page.keyboard.press('Enter')
    assert page.evaluate("document.activeElement.id === 'main'")
    page.get_by_role('button',name='All findings').click()
    page.wait_for_selector('.overlap-item')
    assert page.locator('.detail h2').inner_text()=='Group overlap'
    page.screenshot(path=str(out/'splitreplay-findings.png'),full_page=True)
    page.get_by_role('button',name='Needs attention').click()
    assert page.locator('#findings table tbody tr').count()==2
    page.get_by_role('button',name='Evaluation',exact=True).click()
    assert 'GroupShuffleSplit' in page.locator('#code-snippet').inner_text()
    assert page.get_by_role('heading', name='Class coverage').is_visible()
    assert page.get_by_role('heading', name='Preprocessing diagnostics').is_visible()
    page.evaluate('window.scrollTo(0, 0)')
    page.screenshot(path=str(out/'splitreplay-evaluation.png'),full_page=True)
    page.get_by_role('button',name='Dataset',exact=True).click()
    assert page.locator('#dataset table tbody tr').count()==8
    page.get_by_role('button',name='New audit').click()
    page.wait_for_selector('dialog[open]')
    page.locator('#group').select_option('label')
    assert page.locator('#run').is_disabled()
    assert 'different column' in page.locator('#validation-note').inner_text()
    page.locator('#group').select_option('')
    assert 'group / entity ID' in page.locator('#validation-note').inner_text()
    page.locator('#group').select_option('subject_id')
    assert page.locator('#run').is_enabled()
    page.screenshot(path=str(out/'splitreplay-config.png'))
    page.locator('#file').set_input_files({'name':'bad.csv','mimeType':'text/csv','buffer':b'a,b\n1,2'})
    page.wait_for_selector('#form-error:not([hidden])')
    assert page.locator('#run').is_disabled()
    page.locator('#file').set_input_files({'name':'sample.csv','mimeType':'text/csv','buffer':client.get('/api/demo.csv').content})
    page.wait_for_function("document.querySelector('#schema-status').textContent.includes('1,404 rows')")
    page.get_by_role('button',name='Run audit').click()
    page.wait_for_function("document.querySelector('#audit-id').textContent.startsWith('RUN-')")
    assert 'Audit complete' in page.locator('#notice-text').inner_text()
    with page.expect_download() as d:
        page.get_by_role('button',name='Export report').click()
    downloaded=json.loads(Path(d.value.path()).read_text())
    assert downloaded['dataset']=='sample.csv' and downloaded['alternative']['evidence']['group_overlap']==0
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path=str(out/'splitreplay-mobile.png'),full_page=True)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert page.locator('#overview .mobile-chart').is_visible()
    assert not page.locator('#overview .bar-chart').is_visible()
    assert page.evaluate("[...document.querySelectorAll('#overview .table-wrap')].every(el => el.scrollWidth <= el.clientWidth + 1)")
    assert not errors, errors
    print('Browser UI smoke passed: 4 views, filters, error state, upload, rerun, export, mobile layout; in-process API bridge.')
    browser.close()
