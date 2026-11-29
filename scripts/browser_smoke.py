"""Browser regression suite: live HTTP in CI, optional in-process bridge locally."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from math import isclose
from pathlib import Path
from statistics import mean, stdev
from urllib.parse import urlsplit

import httpx
from fastapi.testclient import TestClient
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.main import app
from app.middleware import MAX_REQUEST_BYTES


def check_repeated_report(report: dict, seed: int) -> None:
    """Recompute descriptive statistics from the synthetic demo's actual runs."""
    repeated = report['repeated']
    assert report['config']['repeats'] == repeated['requested'] == repeated['completed'] == 3
    assert repeated['skipped'] == []
    assert repeated['class_count'] == 2
    assert repeated['fixed_original'] is False
    assert [run['seed'] for run in repeated['runs']] == [(seed + i) % (2**32) for i in range(3)]
    for side in ('original', 'alternative'):
        for run in repeated['runs']:
            scores = run[side]
            assert scores['train_class_count'] == scores['test_class_count'] == 2
            assert scores['train_rows'] + scores['test_rows'] == report['schema']['rows']
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            values = [run[side][metric] for run in repeated['runs']]
            assert all(0 <= value <= 1 for value in values)
            assert report[side][metric] == values[0]
            expected = {'mean': mean(values), 'sample_sd': stdev(values),
                        'min': min(values), 'max': max(values)}
            actual = repeated['summary'][side][metric]
            assert all(isclose(actual[key], value, rel_tol=1e-12, abs_tol=1e-12)
                       for key, value in expected.items()), (side, metric, actual, expected)


def check_http(base_url: str) -> bytes:
    with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
        health = client.get('/api/health')
        health.raise_for_status()
        assert health.json() == {'status': 'ok'}
        response = client.get('/')
        response.raise_for_status()
        directives = {
            parts[0]: parts[1:]
            for directive in response.headers['content-security-policy'].split(';')
            if (parts := directive.split())
        }
        assert directives['script-src'] == ["'self'"], directives['script-src']
        assert directives['connect-src'] == ["'self'"], directives['connect-src']
        sample = client.get('/api/demo.csv')
        sample.raise_for_status()
        csv = sample.content
        files = {'file': ('sample.csv', csv, 'text/csv')}
        schema = client.post('/api/schema', files=files)
        schema.raise_for_status()
        assert schema.json()['rows'] == 1404
        audit = client.post('/api/audit', files=files, data={'target': 'label', 'group': 'subject_id'})
        audit.raise_for_status()
        assert audit.json()['alternative']['evidence']['group_overlap'] == 0
        assert audit.headers['cache-control'] == 'no-store'
        joint = client.post('/api/audit', files=files, data={
            'target': 'label', 'group': 'subject_id', 'strategy': 'joint',
        })
        joint.raise_for_status()
        alternative = joint.json()['alternative']
        assert 'repeated' not in joint.json()
        assert alternative['evidence']['group_overlap'] == 0
        assert alternative['evidence']['duplicate_patterns'] == 0
        assert alternative['partition']['component_count'] == 48
        repeated = client.post('/api/audit', files=files, data={
            'target': 'label', 'group': 'subject_id', 'strategy': 'joint', 'repeats': 3,
        }, timeout=90)
        repeated.raise_for_status()
        check_repeated_report(repeated.json(), seed=42)
        assert repeated.headers['cache-control'] == 'no-store'
        for invalid in ({'repeats': 2}, {'repeats': 6}, {'strategy': 'time', 'repeats': 3}):
            rejected = client.post('/api/audit', files=files, data=invalid)
            assert rejected.status_code == 422, rejected.text
        bad = client.post('/api/schema', files={'file': ('bad.csv', b'a,b\n1,2', 'text/csv')})
        assert bad.status_code == 422
        # Iterable content exercises a real chunked HTTP upload without Content-Length.
        block = b'x' * 65_536
        blocks = (block for _ in range(MAX_REQUEST_BYTES // len(block) + 1))
        oversized = client.post('/api/schema', content=blocks, headers={'Content-Type': 'application/octet-stream'})
        assert oversized.status_code == 413, oversized.text
        assert oversized.headers['cache-control'] == 'no-store'
        print('HTTP smoke passed: static assets, schema, audit, invalid CSV, chunked body limit.')
        return csv


def attach_bridge(page: Page, client: TestClient) -> bytes:
    static = ROOT / 'app/static'
    html = (static / 'index.html').read_text(encoding='utf-8')
    html = html.replace('<link rel="stylesheet" href="/assets/style.css">', '<style>' + (static / 'style.css').read_text(encoding='utf-8') + '</style>')
    for script in ('report.js', 'app.js'):
        html = html.replace(f'<script defer src="/assets/{script}"></script>', '')

    def bridge(path, entries):
        data, files = {}, {}
        for key, value in entries:
            if isinstance(value, dict):
                files[key] = (value['name'], bytes(value['bytes']), 'text/csv')
            else:
                data[key] = value
        response = client.post(path, data=data, files=files)
        return {'status': response.status_code, 'body': response.json()}

    page.expose_function('auditBridge', bridge)
    page.set_content(html)
    page.evaluate("""() => {
      window.fetch = async (path, opts) => {
        const entries = [];
        for (const [key, value] of opts.body.entries()) {
          entries.push([key, value instanceof File ? {name: value.name, bytes: Array.from(new Uint8Array(await value.arrayBuffer()))} : value]);
        }
        const result = await window.auditBridge(path, entries);
        return {ok: result.status >= 200 && result.status < 300, status: result.status, json: async () => result.body};
      };
    }""")
    for script in ('report.js', 'app.js'):
        page.add_script_tag(content=(static / script).read_text(encoding='utf-8'))
    return client.get('/api/demo.csv').content


def check_responsive_navigation(page: Page) -> None:
    """Check destination focus and local table scrolling across narrow layouts."""
    for width in (320, 390, 850, 1440):
        page.set_viewport_size({'width': width, 'height': 844})
        expect(page.get_by_role('link', name='Sample CSV')).to_be_visible()
        for view in ('overview', 'findings', 'evaluation', 'dataset'):
            nav = page.locator(f'[data-view="{view}"]')
            nav.click()
            expect(nav).to_have_attribute('aria-current', 'page')
            expect(page.locator('#page-title')).to_be_focused()
            expect(page.locator(f'#{view}')).to_be_visible()
            assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), (width, view)
            assert page.locator('#page-title').evaluate(
                '(el) => el.getBoundingClientRect().top >= 0 && el.getBoundingClientRect().bottom <= innerHeight'
            ), (width, view)
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.locator('[data-view="overview"]').click()


def check_workspace(page: Page, sample_csv: bytes, out: Path) -> None:
    page.wait_for_selector('.metric-value',timeout=30_000)
    assert page.locator('.metric-value').all_text_contents()==['100.0%','66.1%','-33.9 pp','2']
    page.screenshot(path=str(out/'splitreplay-overview.png'),full_page=True)
    page.evaluate("location.hash = 'constructor'")
    expect(page).to_have_url(re.compile(r'#overview$'))
    page.get_by_role('link', name='Skip to main content').focus()
    page.keyboard.press('Enter')
    assert page.evaluate("document.activeElement.id === 'main'")
    check_responsive_navigation(page)
    page.get_by_role('button',name='All findings').click()
    expect(page.locator('#page-title')).to_be_focused()
    page.wait_for_selector('.overlap-item')
    assert page.locator('.detail h2').inner_text()=='Group overlap'
    page.locator('#findings .finding-name').first.click()
    expect(page.locator('#findings .detail h2')).to_be_focused()
    page.screenshot(path=str(out/'splitreplay-findings.png'),full_page=True)
    page.get_by_role('button',name='Needs attention').click()
    expect(page.get_by_role('button',name='Needs attention')).to_be_focused()
    assert page.locator('#findings table tbody tr').count()==2
    page.get_by_role('button',name='Evaluation',exact=True).click()
    assert 'GroupShuffleSplit' in page.locator('#code-snippet').inner_text()
    assert page.get_by_role('heading', name='Class coverage').is_visible()
    assert page.get_by_role('heading', name='Preprocessing diagnostics').is_visible()
    expect(page.get_by_role('heading', name='Repeated holdouts')).to_have_count(0)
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
    page.locator('#file').set_input_files({'name':'sample.csv','mimeType':'text/csv','buffer':sample_csv})
    # String predicates can invoke eval, which the production CSP forbids.
    expect(page.locator('#schema-status')).to_contain_text('1,404 rows', timeout=30_000)
    expect(page.locator('#form-error')).to_be_hidden()
    expect(page.locator('#run')).to_be_enabled()
    page.locator('#strategy').select_option('joint')
    page.locator('#group').select_option('')
    expect(page.locator('#run')).to_be_disabled()
    page.locator('#group').select_option('subject_id')
    expect(page.locator('#run')).to_be_enabled()
    page.locator('#repeats').select_option('3')
    page.locator('#strategy').select_option('time')
    # A column is selected solely to test the incompatible configuration, not to run a time audit.
    page.locator('#time').select_option('delta')
    expect(page.locator('#run')).to_be_disabled()
    expect(page.locator('#validation-note')).to_contain_text('requires one evaluation')
    page.locator('#repeats').select_option('1')
    expect(page.locator('#run')).to_be_enabled()
    page.locator('#time').select_option('')
    page.locator('#strategy').select_option('joint')
    page.locator('#repeats').select_option('3')
    page.locator('#seed').fill(str(2**32 - 1))
    expect(page.locator('#run')).to_be_enabled()
    page.get_by_role('button',name='Run audit').click()
    expect(page.locator('#audit-id')).to_have_text(re.compile(r'^RUN-\d+$'), timeout=90_000)
    expect(page.locator('#notice-text')).to_contain_text('Audit complete')
    page.get_by_role('button', name='Export report').click()
    dialog = page.get_by_role('dialog', name='Choose report scope')
    expect(dialog).to_be_visible()
    expect(dialog).to_contain_text('group identifiers')
    expect(page.get_by_role('button', name='Download aggregate JSON')).to_be_focused()
    dialog.get_by_role('button', name='Cancel').click()
    expect(dialog).to_be_hidden()
    page.get_by_role('button', name='Export report').click()
    with page.expect_download() as d:
        dialog.get_by_role('button', name='Download full JSON').click()
    downloaded=json.loads(Path(d.value.path()).read_text())
    assert d.value.suggested_filename == 'splitreplay-audit.json'
    assert downloaded['report_version'] == 1 and downloaded['scope'] == 'full'
    assert downloaded['original']['evidence']['group_examples']
    assert downloaded['dataset']=='sample.csv' and downloaded['alternative']['evidence']['group_overlap']==0
    assert downloaded['alternative']['evidence']['duplicate_patterns'] == 0
    assert downloaded['alternative']['partition']['component_count'] == 48
    check_repeated_report(downloaded, seed=2**32 - 1)
    page.get_by_role('button', name='Export report').click()
    with page.expect_download() as d:
        dialog.get_by_role('button', name='Download aggregate JSON').click()
    aggregate = json.loads(Path(d.value.path()).read_text())
    assert d.value.suggested_filename == 'splitreplay-aggregate.json'
    assert aggregate['scope'] == 'aggregate'
    assert aggregate['alternative']['accuracy'] == downloaded['alternative']['accuracy']
    assert aggregate['alternative']['partition']['component_count'] == 48
    assert aggregate['config']['strategy'] == 'joint'
    assert aggregate['config']['repeats'] == 3
    assert aggregate['repeated']['summary'] == downloaded['repeated']['summary']
    assert aggregate['repeated']['completed'] == 3
    assert aggregate['repeated']['skipped_count'] == 0
    assert 'runs' not in aggregate['repeated'] and 'skipped' not in aggregate['repeated']
    assert 'dataset' not in aggregate and 'columns' not in aggregate['schema']
    assert 'target' not in aggregate['config'] and 'group' not in aggregate['config']
    assert 'group_examples' not in aggregate['original']['evidence']
    assert 'duplicate_examples' not in aggregate['original']['evidence']
    assert 'train_classes' not in aggregate['original']
    assert all('examples' not in finding for finding in aggregate['findings'])
    assert aggregate['findings'][0]['action'] == downloaded['findings'][0]['action']
    assert aggregate['limitations']
    page.get_by_role('button', name='Evaluation', exact=True).click()
    expect(page.get_by_role('heading', name='Joint holdout boundary')).to_be_visible()
    expect(page.locator('#code-snippet')).to_contain_text('joint_holdout')
    panel = page.locator('section.panel').filter(has=page.get_by_role('heading', name='Repeated holdouts'))
    expect(panel).to_be_visible()
    expect(panel).to_contain_text('3 / 3 paired evaluations completed')
    expect(panel).to_contain_text('Completed seeds: 4294967295, 0, 1.')
    expect(panel).to_contain_text('not confidence intervals')
    expect(panel.locator('tbody tr')).to_have_count(6)
    expect(panel.get_by_role('columnheader', name='Sample SD')).to_be_visible()
    page.screenshot(path=str(out/'splitreplay-repeated.png'), full_page=True)
    page.get_by_role('button', name='Overview', exact=True).click()
    page.set_viewport_size({'width':390,'height':844})
    page.screenshot(path=str(out/'splitreplay-mobile.png'),full_page=True)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert page.locator('#overview .mobile-chart').is_visible()
    assert not page.locator('#overview .bar-chart').is_visible()
    assert page.evaluate("[...document.querySelectorAll('#overview .table-wrap')].every(el => el.scrollWidth <= el.clientWidth + 1)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path, default=ROOT / 'screenshots')
    parser.add_argument('--url', help='Run against an already started HTTP server instead of the transport bridge.')
    parser.add_argument('--http-only', action='store_true', help='Check live HTTP API without launching Chromium.')
    args = parser.parse_args()
    if args.http_only and not args.url:
        parser.error('--http-only requires --url')
    if args.url:
        sample_csv = check_http(args.url)
        if args.http_only:
            return
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        executable = os.environ.get('CHROMIUM_PATH')
        options = {'executable_path': executable} if executable else {}
        browser = playwright.chromium.launch(**options)
        try:
            page = browser.new_page(viewport={'width': 1440, 'height': 1000}, accept_downloads=True)
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            if args.url:
                origin = urlsplit(args.url)
                external_requests = []
                def record_request(request):
                    destination = urlsplit(request.url)
                    if destination.scheme in ('http', 'https') and (
                        destination.scheme, destination.netloc
                    ) != (origin.scheme, origin.netloc):
                        external_requests.append(destination.netloc)
                page.on('request', record_request)
                page.goto(args.url, wait_until='domcontentloaded', timeout=30_000)
                check_workspace(page, sample_csv, args.output)
                assert not external_requests, 'Unexpected external browser requests: ' + str(external_requests)
            else:
                with TestClient(app) as client:
                    sample_csv = attach_bridge(page, client)
                    check_workspace(page, sample_csv, args.output)
            assert not errors, errors
            print('Browser UI smoke passed (' + ('live HTTP' if args.url else 'in-process transport bridge') + ').')
        finally:
            browser.close()


if __name__ == '__main__':
    main()
