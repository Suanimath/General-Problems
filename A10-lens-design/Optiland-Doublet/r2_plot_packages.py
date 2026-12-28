"""Plot official score changes and all three field changes for each package limit."""
from pathlib import Path
from html import escape
import csv
from r2_figure import raster


def chart():
    scores={q["name"]:q for q in csv.DictReader(Path('runs/r2_scores.csv').open())}
    rows=list(csv.DictReader(Path('runs/r2_packages.csv').open()))
    assert len(rows)==6
    C='#132e43';M='#4c697f';T='#047975';L='#d6e3eb';O='#b74915'
    shapes=['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="632" viewBox="0 0 1360 632">',
            '<path d="M0 0H1360V632H0Z" fill="#FCFDFE"/>']
    def put(x,y,text,size=18,color=M,w=400,anchor='start'):
        shapes.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}" font-family="Noto Sans CJK SC, Noto Serif CJK SC, sans-serif" fill="{color}">{escape(text)}</text>')
    def line(a,b,c,d,col=L,w=1.1):
        shapes.append(f'<path d="M{a} {b}L{c} {d}" stroke="{col}" fill="none" stroke-width="{w}"/>')
    put(44,57,"限制镜筒总长时，哪些视场的像质有改善",33,C,700)
    put(45,99,"六轮配对比较均使用同一总长上限、同一传感器调焦规则和相同的内部余量。旧处方重新导出后由同一评分器复测。",19)
    line(45,126,1314,126)
    put(45,166,"总长上限",20,C,700)
    put(199,166,"官方分数降幅",20,C,700)
    put(892,166,"光斑 RMS 减少量，µm",20,C,700)
    put(46,203,"mm",17)
    for j in range(6):
        x=205+92*j
        put(x,203,str(j*2)+'%',16,M,400,'middle');line(x,219,x,526)
    for j,s in enumerate(("0°","1.5°","3°")):
        put(924+160*j,203,s,18,M,500,'middle')
    line(790,148,790,550)
    for r,row in enumerate(rows):
        y=242+51*r
        a=scores[row['old']];b=scores[row['new']]
        put(52,y+7,row["ttl_limit_mm"],22,C,600)
        v=float(row["reduction_pct"])
        shapes.append(f'<rect x="205" y="{y-10}" width="{v*46}" height="20" rx="3" fill="{T}"/>')
        put(215+v*46,y+6,f"{v:.2f}%",17,T,600)
        for k,f in enumerate(("rms0_um","rms15_um","rms3_um")):
            x=924+160*k
            change=float(a[f])-float(b[f])
            col=T if change>=0 else O
            pct=min(1.,abs(change)/.21)
            shapes.append(f'<rect x="{x-76}" y="{y-22}" width="152" height="44" rx="4" fill="{col}" fill-opacity="{.06+.22*pct}"/>')
            put(x,y+7,f"{change:+.4f}".replace('-','−'),20,col,600,'middle')
    put(45,564,"条形长度表示相对同总长上限的旧处方，分数降低了多少。",17)
    put(846,564,"正值表示改善，负值表示该视场退步。",17)
    line(45,585,1314,585)
    put(45,615,"这些总长上限用于工程对照。正式挑战没有总长限制。各轮搜索预算有差异，图中只比较成品处方。",17)
    shapes.append("</svg>")
    Path("runs/r2_lengths.svg").write_text('\n'.join(shapes))
    raster("runs/r2_lengths")


if __name__=="__main__":chart()
