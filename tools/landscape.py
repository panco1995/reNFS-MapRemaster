"""Refine the source landforms, retaining road anchors and legacy landmarks."""
import re
import numpy as np

from mesh import UP, unit, y_up
from road import STEPS


def refine(t, steps):
    for _ in range(steps):
        a,b,c = t.transpose(1,0,2)
        ab,bc,ca = (a+b)/2,(b+c)/2,(c+a)/2
        t = np.concatenate([np.stack(tri,1) for tri in
                           [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]])
    return t


def terrain(g, name, mat, t, detail):
    projection = np.abs(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])).argmax(axis=1)
    if detail:
        # Use barycentric weights to lock the entire boundary, including where
        # detailed triangles meet unrefined terrain or a different material.
        weights = refine(np.eye(3)[None],3)
        span = np.ptp(t,axis=1).max(1)
        t = (weights[None]@t[:,None]).reshape(-1,3,3)
        projection = np.repeat(projection,len(weights))
        x,y,z = t.transpose(2,0,1)
        h = np.sin(.44*x+.37*y+.29*z)+.53*np.sin(1.6*x-.48*z)*np.cos(1.7*y)
        h += .28*np.cos(2.7*x+2.1*y-.67*z)+.17*np.sin(4.3*y+2.8*z)
        amp = np.minimum(span*.032,.95 if mat=="Gneiss" else .10)
        fade = np.minimum(weights.min(axis=2)*6,1)
        t[:,:,2] += h*(amp[:,None,None]*fade).reshape(-1,3)
    n = unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
    # Dominant-axis planar mapping avoids the original low-res UV atlas.
    uv = np.empty(t.shape[:-1]+(2,))
    for i,axes in enumerate(((1,2),(0,2),(0,1))):
        uv[projection==i] = t[projection==i][:,:,axes]
    uv /= [9,-9] if mat=="Gneiss" else [5,-5]
    if detail and mat=="Gneiss":
        snow = (n[:,2]>.66)&(t[:,:,2].mean(1)>134)
        if snow.any():
            g.triangles(name,"Snow",t[snow],uv[snow])
        t,uv = t[~snow],uv[~snow]
    if len(t):
        g.triangles(name,mat,t,uv)


def conifer(g, name, rng):
    # Shared meshes, individual branch whorls, drooping tips and broken snow caps.
    g.boxes(name,"Trunk",[[0,0,4.1]],[.33,0,0],[0,.33,0],[0,0,8.4])
    for layer in range(19):
        f = layer/19
        for b in range(8):
            theta = b*np.pi/4 + 2.4*layer + rng.uniform(-.3,.3)
            v = np.array([np.cos(theta),np.sin(theta),0])
            w = np.cross(UP,v)
            r = (2.24-1.97*f)*rng.uniform(.74,1.21)
            root = UP*(1.65+8.4*f+rng.uniform(-.24,.24))
            u = np.linspace(0,1,10)[:,None]
            spine = root + v*r*u + UP*((.3-.98*(1-f))*np.sqrt(u)+.17*u**4)
            radius = (.15+.23*(1-f))*(1-u**1.65)
            for side in (-1,1):
                fringe = spine + radius*(w*side-UP*1.25-v*.2)*rng.uniform(.53,1.7,(10,1))
                fringe[::2] -= UP*radius[::2]*.7
                g.strip(name,"Fir" if rng.random()<.55 else "Spruce",spine,fringe,flip=side<0)
                if rng.random()<.74:
                    a = spine+UP*radius*.12
                    g.strip(name,"Frost",a,a+(fringe-spine)*rng.uniform(.45,.84),flip=side<0)


def forest(g,r,rng):
    for variant in range(3):
        name = f"Silver_fir_{variant}"
        conifer(g,name,rng)
        for i in range(16):
            # Stagger the nearest trees to retain a view of the exit signs.
            s = round((435.75+2.14*i+.65*variant+rng.uniform(-.25,.25))*STEPS)
            h = rng.uniform(.83,1.69)
            angle = rng.uniform(0,np.pi)
            pos = r.c[s]+r.left[s]*rng.uniform(11.9,15.1)-UP*.65
            g.instances[name].append(dict(translation=y_up(pos).tolist(),scale=[h]*3,
                                          rotation=[0,np.sin(angle),0,np.cos(angle)]))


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
            if p.name.startswith("TREEWALL MID1") and m in ("fht1","fht3"):
                continue  # retain only the distant tree line behind the new firs
            if near and p.kind=="CNK" and (m=="rda6" and 408<=p.station<=432 or
                                          m=="bar5" and 392<=p.station<=400):
                continue
            if near and p.kind=="OBJ" and re.search(r"\d+k_",p.name) and 392<=p.station<=464:
                if m=="sgn1":
                    speed_sign(g,r,p,tri)
                continue
            if m.startswith(("cla","snw")) or m in ("rock","cl10","cl11","cl15","rda5","rdl1"):
                mat = "Snow" if m.startswith("snw") or m in ("rda5","rdl1") else "Gneiss"
                terrain(g,label,mat,tri,near)
                continue
            if m in ("cem3","cem4","rda2","grv1","rda6","rda3"):
                terrain(g,label,"Concrete" if m.startswith("cem") else "Asphalt",tri,False)
                continue
        uv = alps.uv[p.faces[:,:,1]]*[1,-1]+[0,1]
        g.triangles(label,"Legacy_"+m,tri,uv)
    if not original:
        forest(g,r,rng)
        banks(g,r,rng)
