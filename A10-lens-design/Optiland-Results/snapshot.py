"""Archive a compact score-only snapshot from the public competitions pages."""
from datetime import datetime,timezone
from urllib.request import urlopen,Request
from pathlib import Path
import json,re,math
from concurrent.futures import ThreadPoolExecutor
SLUGS={'rms':'minimize-rms-spot-size','wide_angle':'wide-angle-lens-optimization','doublet':'minimize-chromatic-aberration'}
def leaderboard(item):
 c,slug=item
 url='https://www.optiland.org/competitions/'+slug
 req=Request(url,headers={'User-Agent':'Mozilla/5.0','Cache-Control':'no-cache'})
 with urlopen(req,timeout=18)as response:
  src=response.read().decode().replace(chr(92)+'"','"')
 hits=r'"score":([0-9.eE+-]+),[^{}]*?"competition_slug":"'+re.escape(slug)+r'",[^{}]*?"rank":([0-9]+)'
 rows={int(n):float(v)for v,n in re.findall(hits,src)}
 if 1 not in rows or rows[1]!=min(rows.values()) or not all(math.isfinite(x) and x>=0. for x in rows.values()):
  raise ValueError('Could not determine leader for '+c)
 return c,dict(slug=slug,scores=[rows[k]for k in sorted(rows)])
def capture():
 ts=datetime.now(timezone.utc)
 doc={'retrieved_utc_minute':ts.strftime('%Y-%m-%d %H:%M UTC'),'source':'Public competition pages, scores in page data rounded to ten decimal places'}
 with ThreadPoolExecutor(max_workers=3)as pool:
  doc.update(pool.map(leaderboard,SLUGS.items()))
 out=Path(__file__).parent/'snapshots'/(ts.strftime('%Y%m%dT%H%MZ')+'.json')
 data=json.dumps(doc,ensure_ascii=False,indent=2)+'\n'
 if not out.exists():out.write_text(data)
 elif out.read_text()!=data:raise ValueError('Snapshot already exists from this minute')
 print(out.name,{c:doc[c]['scores'][0]for c in SLUGS})
if __name__=='__main__':capture()

