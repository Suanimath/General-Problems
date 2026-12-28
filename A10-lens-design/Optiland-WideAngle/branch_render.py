"""Optional fixed-scale raster proof of the annular support SVG."""
import sys,ctypes as C
from pathlib import Path
from branch_draw import draw
def call(lib,s,result,args):
 fn=getattr(lib,s);fn.argtypes=args;fn.restype=result;return fn
def render(key):
 draw(key)
 r=C.CDLL("librsvg-2.so.2");c=C.CDLL("libcairo.so.2");g=C.CDLL("libgobject-2.0.so.0")
 P=C.c_void_p;I=C.c_int;B=C.c_char_p
 f=Path("runs/"+key+"_support.svg")
 h=call(r,"rsvg_handle_new_from_file",P,[B,P])(str(f).encode(),None)
 if not h:raise ValueError('SVG')
 im=call(c,"cairo_image_surface_create",P,[I,I,I])(0,1380,880)
 ctx=call(c,"cairo_create",P,[P])(im)
 assert call(r,"rsvg_handle_render_cairo",I,[P,P])(h,ctx)
 assert call(c,"cairo_surface_write_to_png",I,[P,B])(im,str(f.with_suffix('.png')).encode())==0
 call(c,"cairo_destroy",None,[P])(ctx);call(c,"cairo_surface_destroy",None,[P])(im)
 call(g,"g_object_unref",None,[P])(h)
if __name__=='__main__':
 for key in sys.argv[1:]:render(key)
