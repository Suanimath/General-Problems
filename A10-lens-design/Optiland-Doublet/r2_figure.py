"""Deterministic vector plot of measured third-order errors and exact Hilbert projection."""
from pathlib import Path
import json
import math
from html import escape
import ctypes as c

def chart():
    r={d["canonical"]:d for d in json.loads(Path('runs/r2_check.json').read_text())}
    C="#142D42"; G="#007D77"; O="#BE5422"; B="#5D5CA9"; M="#587285"; grid="#D9E5EA"
    w,h=1360,632
    tags=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
          '<rect width="100%" height="100%" fill="#FCFDFE"/>']
    def put(x,y,s,size=20,col=C,weight=400,anchor="start"):
        tags.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{col}" font-weight="{weight}" font-family="Noto Sans CJK SC, Noto Serif CJK SC, sans-serif" font-size="{size}">{escape(s)}</text>')
    def line(a,b,c,d,col=grid,width=1.2):
        tags.append(f'<path d="M{a},{b} L{c},{d}" stroke="{col}" fill="none" stroke-width="{width}"/>')
    def dot(x,y,r,col):
        tags.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>')
    def arrow(a,b,col):
        x,y=a;X,Y=b
        dx,dy=X-x,Y-y
        nx,ny=dx/math.hypot(dx,dy),dy/math.hypot(dx,dy)
        line(x,y,X-8*nx,Y-8*ny,col,4.)
        p=f'{X},{Y} {X-18*nx-7*ny},{Y-18*ny+7*nx} {X-18*nx+7*ny},{Y-18*ny-7*nx}'
        tags.append(f'<polygon fill="{col}" points="{p}"/>')
    t=r['plane']['third_order_um']
    a=r['plane']['fields'][0]
    e=a['scaled_error_um'];f=a['scaled_fit_um']
    u=(t*t+f*f-e*e)/(2*t);v=math.sqrt(f*f-u*u)
    corr=(u-t)/e
    put(44,58,"为什么低阶像差最小的双片，在全孔径下可能落后",34,C,700)
    put(45,100,"d 线真实光线与三阶模型对照。去除各场质心和一个共用的离焦量，全程不按视场单独调焦。",20,M)
    line(45,130,1312,130);line(687,160,687,550)
    put(45,180,"缩放孔径与物方方向正弦",24,C,700)
    put(727,180,"前顶点光阑的高阶补偿",24,C,700)
    put(45,217,"归一化 RMS，µm",18,M)
    labels=[("plane","前顶点",G),("track150","短筒",B),("alt11","后顶点",O)]
    for k,(_,legend,color) in enumerate(labels):
        x=306+112*k
        line(x,208,x+24,208,color,4.);put(x+31,215,legend,18,color,600)
    def yy(value):return 503-(value-1.2)*158.
    xx=lambda k:104+k*102
    for a in (1.2,1.6,2.,2.4,2.8):
        line(104,yy(a),621,yy(a))
        put(90,yy(a)+6,f'{a:.1f}',17,M,400,'end')
    for j,k in enumerate([32,16,8,4,2,1]):
        put(xx(j),535,'1' if k==1 else '1/'+str(k),17,M,400,'middle')
    for key,_,color in labels:
        pts=[(xx(j),yy(item['scaled_fit_um']))for j,item in enumerate(r[key]['fields'][::-1])]
        for p,q in zip(pts,pts[1:]):line(*p,*q,color,3.3)
        for p in pts:dot(*p,5,color)
    put(359,567,"共同缩放比例",17,M,400,"middle")
    put(727,217,f"全孔径时，三阶残差与高阶余量的夹角余弦为 {corr:.3f}。",18,M)
    origin=(800.,482.)
    target=(origin[0]+t*168,482.)
    exact=(origin[0]+u*168,482.-v*168)
    arrow(origin,target,B)
    arrow(target,exact,O)
    arrow(origin,exact,G)
    dot(*origin,5,C);dot(*exact,5,G)
    put(1040,518,f"三阶预测  {t:.3f} µm",19,B,600,"middle")
    put(1142,323,f"高阶余量  {e:.3f} µm",19,O,600,"middle")
    put(890,265,f"追迹结果  {f:.3f} µm",19,G,600,"middle")
    put(727,566,"箭头表示同一加权残差空间内的矢量，长度按比例绘制。",17,M)
    line(45,586,1312,586)
    put(45,616,"左图纵轴为实际单色 RMS 除以缩放比例的三次方。两图均用于比较像差模型，比赛使用三色综合评分。",17,M)
    tags.append('</svg>')
    Path('runs/r2_highorder.svg').write_text('\n'.join(tags))
    print('cubic',t,'remainder',e,'measured',f,'cosine',corr)


def raster(stem='runs/r2_highorder'):
    r=c.CDLL("librsvg-2.so.2")
    v=c.CDLL("libcairo.so.2")
    p=c.c_void_p;k=c.c_int;o=c.c_char_p
    def call(obj,name,returns,sig,*args):
        f=getattr(obj,name);f.argtypes=sig;f.restype=returns;return f(*args)
    s=call(r,'rsvg_handle_new_from_file',p,[o,p],(stem+'.svg').encode(),None)
    assert s
    canvas=call(v,'cairo_image_surface_create',p,[k,k,k],0,1360,632)
    ctx=call(v,'cairo_create',p,[p],canvas)
    assert call(r,'rsvg_handle_render_cairo',k,[p,p],s,ctx)
    assert call(v,'cairo_surface_write_to_png',k,[p,o],canvas,(stem+'.png').encode())==0
    call(v,'cairo_destroy',None,[p],ctx)
    call(v,'cairo_surface_destroy',None,[p],canvas)
    call(c.CDLL('libgobject-2.0.so.0'),'g_object_unref',None,[p],s)


if __name__=="__main__":
    chart()
    raster()
