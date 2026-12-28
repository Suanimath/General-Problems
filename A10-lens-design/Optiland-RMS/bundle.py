from pathlib import Path
import hashlib,zipfile,json,math,ast
def read(p):return json.loads(Path(p).read_text())
r=read('best.report.json')
cli=read('logs/cli.json')
assert cli['official'] and cli['eligible'] and cli['score']==r['score'] and not cli['violations']
s=r['score']
table=['| 处方 | M ↓ | 五视场综合 RMS (µm) |','|---|---:|---:|']
for label in ['ex60','s06','m308','d29','L11','fixed','priced','endproj320','endE9','E9','best']:
 d=read(label+'.report.json')
 assert d['official'] and d['eligible'] and d['score']>=s
 table.append('| %s | %.10g | %.6f |'%(label,d['score'],25*math.sqrt(d['score'])))
text=f"""# Optiland RMS 六片镜头

本地锁定评测器 2.1.0 和独立命令行均通过。未线上提交。最佳处方见 [best.optiland.json](best.optiland.json)，[完整约束和评分](best.report.json)，[方法、消融和复核命令](METHODS.md)。

2026-12-27 查阅[公开榜单](https://www.optiland.org/competitions)，前三名分数为 4.9069e-5、1.2787e-4 和 1.9584e-4。当前设计排在第 2、3 名之间，距榜首仍需将综合 RMS 降低 {100*(1-math.sqrt(4.9069e-5/s)):.2f}%。综合 RMS 是各视场 RMS 的平方平均再开方，等于 25√M µm。

""" + '\n'.join(table)+'\n\n## 独立追迹复核\n\n前三列为视场角、官方 RMS、自研追迹 RMS。\n\n```\n'+Path('logs/verify.txt').read_text()+'```\n'
Path('README.md').write_text(text)
print(text[:720])
for f in Path().glob('*.py'):ast.parse(f.read_text())
for f in Path().glob('*.usage'):f.rename('logs'/f)
files=[p for p in sorted(Path('.').rglob('*')) if p.is_file() and p.suffix not in {'.so','.pyc','.zip'} and p.name!='SHA256SUMS']
Path('SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files))
with zipfile.ZipFile('Optiland-RMS.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in files+[Path('SHA256SUMS')]:z.write(p,'Optiland-RMS/'+str(p))
with zipfile.ZipFile('Optiland-RMS.zip') as z:assert z.testzip()==None
