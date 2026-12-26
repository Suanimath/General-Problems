"""Browser smoke checks on the exported file, with no external resources."""
from argparse import ArgumentParser
from pathlib import Path
from playwright.sync_api import sync_playwright


def test(html,output,chrome):
    output.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as playwright:
        args={"executable_path":str(chrome)} if chrome else {}
        browser=playwright.chromium.launch(headless=True,args=["--disable-gpu"],**args)
        for w,scheme in [(1320,"light"),(844,"dark"),(412,"light"),(320,"dark")]:
            page=browser.new_page(viewport={"width":w,"height":1040},color_scheme=scheme)
            failures=[]
            page.on("pageerror",lambda e:failures.append(str(e)))
            page.on("request",lambda r:failures.append(r.url) if r.url.startswith("http") else None)
            page.goto(html.resolve().as_uri())
            if failures:
                raise RuntimeError(failures)
            page.wait_for_function("() => cache.size>0")
            page.wait_for_function("() => document.fonts.status==='loaded'")
            page.screenshot(path=output/f"{w}-top.png")
            page.locator("#atlas").screenshot(path=output/f"{w}-atlas.png")
            check(page,w)
            for key in page.locator("#group option").evaluate_all("opts=>opts.map(o=>o.value)"):
                page.select_option("#group",key)
                page.check("#bias")
                assert page.locator("#verdict").inner_text()
                assert page.locator("#matched tbody tr").count()>=13
                check(page,w)
                if page.locator("#expand").is_visible():
                    page.locator("#expand").click()
                assert page.locator("button.rank").count()==page.locator("#trial option").count()
                page.select_option("#base","jh")
                page.locator('button.rank[data-key="band"]').click()
                assert page.input_value("#trial")=="band"
                page.select_option("#base","band")
                assert "相同" in page.locator("#verdict").inner_text()
                page.uncheck("#bias")
                check(page,w)
            page.select_option("#grid","32")
            assert page.locator("#shorttable tr").count()>5
            page.select_option("#case","4")
            page.select_option("#control","LL")
            page.select_option("#model","patch9")
            page.locator("#frame").focus()
            page.keyboard.press("End")
            page.wait_for_function("() => cache.has(99)")
            assert page.locator("#imgerror").is_hidden()
            assert "patch9" in page.locator("#aggregate").inner_text()
            assert page.locator("#frameLabel").inner_text()=="19"
            assert page.evaluate("()=>byId('modelimg').getContext('2d').getImageData(5,1,1,1).data[3]===255")
            if w==1320:
                page.evaluate("async()=>{for(let c=1;c<=4;c++)for(let j=0;j<20;j++){byId('case').value=c;byId('frame').value=j;await atlas()}}")
                assert page.evaluate("()=>cache.size")==80
            check(page,w)
            if failures:
                raise AssertionError(failures)
            print(w,scheme,"OK",flush=True)
            page.close()
        browser.close()


def check(page,w):
    problems=page.evaluate("""()=>Array.from(document.querySelectorAll('body,main,section,figure,select,table,div.rank,button,.split>*')).filter(e=>e.offsetWidth>0 && (e.getBoundingClientRect().right>document.documentElement.clientWidth+1 || e.scrollWidth>e.clientWidth+2)).map(e=>[e.tagName,e.id,e.className,e.scrollWidth,e.clientWidth])""")
    if problems:
        raise ValueError((w,problems))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("html",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--chrome",type=Path)
    test(**vars(p.parse_args()))
