import os;os.chdir(os.path.dirname(os.path.abspath(__file__)))
from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/opt/google/chrome/chrome',headless=True,args=['--disable-gpu','--disable-background-networking','--no-first-run','--disable-dev-shm-usage','--renderer-process-limit=2'])
 for scheme,width in [('light',736),('dark',330)]:
  page=b.new_page(viewport={'width':width,'height':840},color_scheme=scheme)
  page.set_default_timeout(180000)
  page.route('https://**',lambda route:route.abort())
  errors=[]
  page.on("pageerror",lambda e: errors.append(str(e)))
  page.goto((Path.cwd()/'lens-review.html').as_uri(),wait_until='domcontentloaded')
  print(scheme,width,len(page.frames))
  frame=page.frame_locator('iframe')
  if len(page.frames)==1:frame=page
  r=frame.locator('#optiland-dec-lenses')
  r.wait_for(timeout=180000)
  for name,count in [('wide_angle',4),('doublet',3),('rms',5),('bond',5)]:
   r.locator('[data-design]').select_option(name)
   assert r.locator('[data-field] option').count()==count
   for v in range(count):
    r.locator('[data-field]').select_option(str(v))
    assert r.locator('polyline').count()==7
    assert r.locator('polygon').count()in (2,6,8)
    assert 'NaN' not in r.locator('svg').inner_html()
   print(name,r.locator('[data-highlight]').inner_text())
   if name in ('wide_angle','doublet','rms'):
    r.screenshot(path='optics_'+name+'_'+str(width)+'.png',timeout=180000)
   check=r.evaluate('(el)=>[el.scrollWidth,el.clientWidth,el.querySelector("svg").getBoundingClientRect().height]')
   assert check[0]<=check[1]+1 and check[2]>50,check
  print('errors',errors)
  assert not errors
  page.close()
 b.close()

