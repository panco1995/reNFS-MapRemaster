"""Refine the source landforms, retaining road anchors and legacy landmarks."""
import re
import numpy as np

from highlands import highlands, skyline
from mesh import UP
from road import STEPS
from vegetation import plant


def terrain(g, name, mat, t):
    projection = np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])).argmax(axis=1)
    # Dominant-axis planar mapping avoids the original low-res UV atlas.
    uv = np.empty(t.shape[:-1]+(2,))
    for i,axes in enumerate(((1,2),(0,2),(0,1))):
        uv[projection==i] = t[projection==i][:,:,axes]
    uv /= [9,-9] if mat=="Gneiss" else [5,-5]
    g.triangles(name,mat,t,uv)


def banks(g,r,rng):
    for side in (-1,1):
        sl = slice(436*STEPS,471*STEPS+1)
        c = r.c[sl]+side*r.half[sl]
        l = side*r.left[sl]
        d = r.d[sl,None]
        amplitude = .51+.14*np.sin(d*.43)+rng.uniform(0,.2,d.shape)
        amplitude *= np.minimum(1,np.minimum(d-d[0],d[-1]-d)/8)
        foot = .67+.24*np.cos(d*.37)+rng.uniform(-.2,.2,d.shape)
        last = c+foot*l-UP*.18
        for x,z in [(.15,.11),(.48,.72),(1.32,1),(2.1,.79),(3.3,-.45)]:
            p = c+(foot+x)*l+UP*(amplitude*z+rng.uniform(-.05,.05,d.shape))
            g.strip("Ploughed_snow","Snow",last,p,flip=side<0,smooth=True)
            last = p


def speed_sign(g,r,part,tri):
    number = re.search(r"(\d+)k_",part.name).group(1)
    s = part.station*STEPS
    side = 1 if part.side=="L" else -1
    l,f = r.left[s]*side,r.forward[s]*side
    center = (tri.min((0,1))+tri.max((0,1)))/2+UP*.79
    g.boxes("Signs","Steel",[center-1.39*UP],f*.095,l*.095,UP*3.1)
    angles = np.linspace(0,2*np.pi,49)
    xy = np.stack([np.cos(angles),np.sin(angles)],1)
    points = center + .73*(xy[:,:1]*l+xy[:,1:]*UP)
    g.strip("Signs","Steel",points-.06*f,points)
    for delta,mat in [(0,"Limit"+number),(-.06,"Steel")]:
        triangles = np.stack([np.tile(center,(48,1)),points[:-1],points[1:]],1)
        tex = .5+xy*[.5,-.5]
        uv = np.stack([np.full((48,2),.5),tex[:-1],tex[1:]],1)
        if delta:
            triangles = triangles[:,::-1]
        g.triangles("Signs",mat,triangles+delta*f,uv)


def surroundings(g, alps, r, original=False, sample=False):
    rng = np.random.default_rng(208)
    patches = []
    buffer = []
    for p in alps.parts:
        tri = alps.triangles(p)
        mid = tri.mean((0,1))
        near = np.linalg.norm(mid-[-220,-815,127])<320
        if sample and not near:
            continue
        m = p.material
        label = "Tile_"+str(int(-mid[1]//240))
        if not original:
            if p.kind=="RD" or (p.kind=="CNK" and 408<=p.station<=432 and (m.startswith("atn") or m=="lamp")):
                continue
            district = near and ((p.kind=="CNK" and 384<=p.station<=464)
                                 or p.name.startswith(("TREEWALL","MESH02","TOPOFMOUNTJORD")))
            if district and m in ("fht1","fht2","fht3"):
                continue
            if near and m in ("mnt1","mnt2"):
                patches.append((tri,True))
                continue
            if near and p.kind=="CNK" and (m=="rda6" and 408<=p.station<=432 or
                                          m=="bar5" and 392<=p.station<=400):
                continue
            if near and p.kind=="OBJ" and re.search(r"\d+k_",p.name) and 392<=p.station<=464:
                if m=="sgn1":
                    speed_sign(g,r,p,tri)
                continue
            if m.startswith(("cla","snw")) or m in ("rock","cl10","cl11","cl15","rda5","rdl1"):
                mat = "Snow" if m.startswith("snw") or m in ("rda5","rdl1") else "Gneiss"
                if district:
                    patches.append((tri,mat=="Gneiss"))
                elif near:
                    buffer.append((tri,mat=="Gneiss"))
                else:
                    terrain(g,label,mat,tri)
                continue
            if m in ("cem3","cem4","rda2","grv1","rda6","rda3"):
                terrain(g,label,"Concrete" if m.startswith("cem") else "Asphalt",tri)
                continue
        uv = alps.uv[p.faces[:,:,1]]*[1,-1]+[0,1]
        g.triangles(label,"Legacy_"+m,tri,uv)
    if not original:
        ground = highlands(g,patches)
        highlands(g,buffer,levels=3)
        skyline(g)
        plant(g,r,ground)
        banks(g,r,rng)
