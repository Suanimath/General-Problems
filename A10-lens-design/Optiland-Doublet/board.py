"""Read the public contest page and keep public ranking fields only."""
from urllib.request import Request,urlopen
from datetime import datetime,timezone
import json,sys,re
URL="https://www.optiland.org/competitions/minimize-chromatic-aberration"
def board():
 with urlopen(Request(URL,headers={'User-Agent':'Mozilla/5.0'}),timeout=20)as r:
  t=r.read().decode().replace(chr(92)+'"','"')
 rows=[]
 for p in re.finditer(r'"score":([0-9.eE+-]+),[^{}]*?"competition_slug":"minimize-chromatic-aberration",[^{}]*?"display_name":"([^"]+)",[^{}]*?"rank":([0-9]+)',t):
  score,name,rank=p.groups()
  rows.append(dict(rank=int(rank),name=name,score=float(score),score_text=score))
 assert rows and min(r['rank']for r in rows)==1
 return dict(url=URL,read_utc=datetime.now(timezone.utc).isoformat(),rows=rows)
if __name__=='__main__':
 print(json.dumps(board(),indent=2))
