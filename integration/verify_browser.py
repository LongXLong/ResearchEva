"""Browser acceptance with clearly labeled synthetic materials; no model-success claim."""
import json, sys
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright
from test_integration import archive, pdf, fixture
from research_eva import storage as s

OUT=Path(__file__).parent/'verification'; OUT.mkdir(exist_ok=True)
sample=OUT/'INTERFACE_TEST_ONLY.zip'
sample.write_bytes(archive({'a.pdf':pdf(),'b.pdf':pdf(),'one/main.py':'def add(a,b):\n    return a+b\n','two/main.py':'def add(a,b):\n    return a+b\n'}))
errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000})
    page.on('pageerror',lambda exc: errors.append(str(exc)))
    page.goto('http://127.0.0.1:5174/plan5/')
    page.locator('[data-action="upload"]').first.wait_for()
    with page.expect_file_chooser() as chooser: page.locator('[data-action="upload"]').first.click()
    chooser.value.set_files(str(sample.resolve()))
    page.locator('[data-input-override="paper"]').wait_for()
    assert page.locator('[data-action="create-draft"]').is_disabled()
    page.locator('[data-input-override="paper"]').select_option('b.pdf')
    page.locator('[data-input-override="code_root"]').select_option('two')
    page.locator('[data-task-name]').fill('BROWSER INTERFACE TEST ONLY')
    assert page.locator('[data-action="create-draft"]').is_enabled()
    assert page.locator('[data-action="launch"]').is_disabled(), 'No configured model key: launch must be disabled'
    page.screenshot(path=str(OUT/'input-confirmation.png'),full_page=True)
    with page.expect_response(lambda r: r.url.endswith('/api/evaluations') and r.request.method=='POST') as created:
        page.locator('[data-action="create-draft"]').click()
    task=created.value.json(); tid=task['id']
    assert task['inputs']=={'paper':'b.pdf','code_root':'two'}
    page.reload()
    page.locator('[data-page="history"]').first.click()
    page.locator(f'[data-task-id="{tid}"]').click()
    page.get_by_text('b.pdf',exact=False).first.wait_for()
    page.screenshot(path=str(OUT/'draft-after-refresh.png'),full_page=True)
    # Synthetic published artifact used solely for UI mapping/download contract validation.
    fixture(tid)
    page.reload(); page.locator('[data-page="history"]').first.click()
    page.locator(f'[data-task-id="{tid}"]').click()
    page.locator('.fidelity-block').wait_for()
    assert page.locator('.stage-item').filter(has_text='Idea Novelty').get_by_text('Not run in this round',exact=False).count() > 0
    assert page.locator('.saved-level').inner_text()=='Inconsistent / Unconfirmed · white'
    assert page.locator('.saved-review').inner_text()=='true'
    source=page.locator('.source-location'); assert source.inner_text()=='main.py:1-2'
    source_url='http://127.0.0.1:5174'+source.get_attribute('href')
    assert 'return a+b' in httpx.get(source_url).text
    with page.expect_popup() as popup: page.locator('[data-action="download"]').first.click()
    # Attachment navigation opens a native download rather than rendering Markdown.
    response=httpx.get(f'http://127.0.0.1:8010/api/evaluations/{tid}/report')
    assert response.content==b'# SYNTHETIC CONTRACT TEST ONLY'
    page.screenshot(path=str(OUT/'synthetic-block-contract.png'),full_page=True)
    assert not errors,errors
    (OUT/'browser-results.json').write_text(json.dumps({'task_id':tid,'real_model_evaluation':False,'upload_select_create_refresh':True,'synthetic_grade_review_source_download':True,'page_errors':errors},ensure_ascii=False,indent=2),encoding='utf-8')
    # Keep synthetic successful results out of the user's history.
    httpx.delete(f'http://127.0.0.1:8010/api/evaluations/{tid}').raise_for_status()
    browser.close()
print('Browser acceptance passed; all result artifacts are SYNTHETIC CONTRACT TEST ONLY')
