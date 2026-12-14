"""Windows GDI+ ile paket gerektirmeyen, 300 dpi PNG çizim yüzeyi."""
import ctypes as c
from uuid import UUID

gd = c.WinDLL("gdiplus")
ptr, ref, real = c.c_void_p, c.byref, c.c_float


def call(name, *args):
    status = getattr(gd,name)(*args)
    if status:
        raise RuntimeError(f"GDI+ {name} ({status})")


class Startup(c.Structure):
    _fields_=[("version",c.c_uint),("callback",ptr),("thread",c.c_int),("codec",c.c_int)]


token=ptr()
call("GdiplusStartup",ref(token),ref(Startup(1)),None)
PNG = (c.c_ubyte*16).from_buffer_copy(UUID("557cf406-1a04-11d3-9a73-0000f81ef32e").bytes_le)


def color(code):
    return c.c_uint(int(code,16) | 0xff000000)


class Canvas:
    def __init__(self,w=1200,h=760):
        self.im,self.g,self.family = ptr(),ptr(),ptr()
        self.brushes,self.pens,self.fonts = {},{},{}
        call("GdipCreateBitmapFromScan0",2*w,2*h,0,0x26200A,None,ref(self.im))
        call("GdipBitmapSetResolution",self.im,real(300),real(300))
        call("GdipGetImageGraphicsContext",self.im,ref(self.g))
        call("GdipGraphicsClear",self.g,color("ffffff"))
        call("GdipSetPageUnit",self.g,2)
        call("GdipScaleWorldTransform",self.g,real(2),real(2),0)
        call("GdipSetSmoothingMode",self.g,4)
        call("GdipSetTextRenderingHint",self.g,4)
        call("GdipCreateFontFamilyFromName","Segoe UI",None,ref(self.family))
        self.fmt=[]
        for alignment in range(3):
            fmt=ptr()
            call("GdipCreateStringFormat",0x5000,0,ref(fmt))
            call("GdipSetStringFormatAlign",fmt,alignment)
            call("GdipSetStringFormatLineAlign",fmt,1)
            self.fmt.append(fmt)

    def brush(self,code):
        if code not in self.brushes:
            brush = ptr()
            call("GdipCreateSolidFill",color(code),ref(brush))
            self.brushes[code]=brush
        return self.brushes[code]

    def rect(self,x,y,w,h,code):
        call("GdipFillRectangle",self.g,self.brush(code),*map(real,(x,y,w,h)))

    def line(self,x,y,u,v,code,width=1):
        if (code,width) not in self.pens:
            pen=ptr()
            call("GdipCreatePen1",color(code),real(width),0,ref(pen))
            self.pens[code,width]=pen
        call("GdipDrawLine",self.g,self.pens[code,width],*map(real,(x,y,u,v)))

    def text(self,x,y,s,size=17,code="43566A",align=0,bold=False):
        if (size,bold) not in self.fonts:
            font=ptr()
            call("GdipCreateFont",self.family,real(size),int(bold),2,ref(font))
            self.fonts[size,bold]=font
        rect=(real*4)(x,y,0,0)
        call("GdipDrawString",self.g,str(s),-1,self.fonts[size,bold],ref(rect),self.fmt[align],self.brush(code))

    def save(self,path):
        call("GdipSaveImageToFile",self.im,str(path),ref(PNG),None)
        for fn,items in [("GdipDeleteBrush",self.brushes.values()),("GdipDeletePen",self.pens.values()),
                         ("GdipDeleteFont",self.fonts.values()),("GdipDeleteStringFormat",self.fmt),
                         ("GdipDeleteFontFamily",[self.family]),("GdipDeleteGraphics",[self.g]),
                         ("GdipDisposeImage",[self.im])]:
            for obj in items:
                call(fn,obj)
