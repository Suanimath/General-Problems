"""Optional SVG rasterizer, requires system librsvg and libcairo."""
import ctypes as c
r=c.CDLL("librsvg-2.so.2")
v=c.CDLL("libcairo.so.2")
p=c.c_void_p
k=c.c_int
o=c.c_char_p
def call(obj,name,returns,sig,*args):
 f=getattr(obj,name);f.argtypes=sig;f.restype=returns;return f(*args)
s=call(r,'rsvg_handle_new_from_file',p,[o,p],b'runs/section.svg',None)
assert s
canvas=call(v,'cairo_image_surface_create',p,[k,k,k],0,1220,565)
ctx=call(v,'cairo_create',p,[p],canvas)
assert call(r,'rsvg_handle_render_cairo',k,[p,p],s,ctx)
assert call(v,'cairo_surface_write_to_png',k,[p,o],canvas,b'runs/section.png')==0
call(v,'cairo_destroy',None,[p],ctx)
call(v,'cairo_surface_destroy',None,[p],canvas)
call(c.CDLL('libgobject-2.0.so.0'),'g_object_unref',None,[p],s)
