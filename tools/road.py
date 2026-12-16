"""Road, tunnel and roadside hardware in the export's Z-up coordinates."""
import numpy as np

from mesh import UP, unit
from pavement import TILE_METRES
from source import subdivide

STEPS = 4
ENTRY, EXIT = 413,435
PASS_START, PASS_END = 384,472


class Road:
    def __init__(self, bounds):
        self.bounds = subdivide(bounds, STEPS)
        self.c = self.bounds.mean(axis=1)
        self.half = (self.bounds[:,0]-self.bounds[:,1])/2
        self.left = unit(self.half)
        self.forward = unit(np.gradient(self.c,axis=0))
        self.up = unit(np.cross(self.forward,self.left))
        self.d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(self.c,axis=0),axis=1))]
        assert np.array_equal(self.bounds[::STEPS],bounds)
        assert self.up[:,2].min()>.90
        for edge in self.bounds.transpose(1,0,2):
            assert (np.sum(np.diff(edge,axis=0)*self.forward[:-1],axis=1)>0).all()

    def build(self, g, route, start=0, end=None):
        end = end if end is not None else (len(self.c)-1)//STEPS
        cuts = list(range(start,end,64))+[end]
        if route==1:
            cuts = sorted(set(cuts) | {s for s in (PASS_START,EXIT,PASS_END) if start<s<end})
        for s,stop in zip(cuts,cuts[1:]):
            idx = slice(s*STEPS,stop*STEPS+1)
            label = f"{route}_{s:04}"
            center, half, lat = self.c[idx], self.half[idx], self.left[idx]
            dist = self.d[idx]
            detailed = route==1 and PASS_START<=s<PASS_END
            snowy = detailed and s>=EXIT
            surface = ("Pass_thaw" if snowy else "Pass_dry") if detailed else "Asphalt"
            paint = "Pass_paint" if detailed else "Paint"
            # Keep width changes, superelevation and embankment edges independent.
            def lane(x):
                return center+x[:,None]*lat

            w = np.linalg.norm(half,axis=1)
            if detailed:
                along = dist-self.d[EXIT*STEPS]
                # Stretch the longitudinal repeat slightly without moving the
                # contact patch or changing the common UV phase at the portal.
                atlas_v = (along+2.5*np.sin(along/21))/TILE_METRES
                damp = np.clip(along/8,0,1)[:,None,None]
                tint_rgb = 1-damp*np.array([.12,.09,.02])
            last, shade = -w, .64
            for x,level in [(-w+.4,.94),(-w*.72,1),(-w*.55,.76),(-w*.43,.98),
                            (-w*.26,.79),(-w*.1,.99),(w*.1,.99),(w*.26,.79),
                            (w*.43,.98),(w*.55,.76),(w*.72,1),(w-.4,.94),(w,.64)]:
                if detailed:
                    # Station-based UVs keep wear paths continuous across chunks.
                    u = .5+np.stack((last,x),1)/w[:,None]*.5
                    v = atlas_v
                    tint = 1-.14*np.sin(dist[:,None]*.18+np.stack((last,x),1)*.3)**2
                    color = tint[:,:,None]*tint_rgb
                else:
                    u,v = np.stack((last,x),1)/5,dist/5
                    color = np.broadcast_to(np.array([shade,level])[None,:,None],(len(x),2,3))
                uv = np.stack([u,np.stack((v,v),1)],2)
                g.strip("Road_"+label,surface,lane(last),lane(x),uv,color,smooth=True)
                last,shade = x,level

            def stripe_uv(distance,phase):
                if not detailed:
                    return None
                v = distance/10+phase
                return np.stack([np.tile([.01,.99],(len(v),1)),np.stack([v,v],1)],2)

            for side in (-1,1):
                pos = lane(side*(w-.33)) + self.up[idx]*.014
                g.strip("Paint_"+label,paint,pos-lat*.075,pos+lat*.075,stripe_uv(dist,side*.23))
                if snowy:
                    taper = np.minimum(dist-self.d[EXIT*STEPS],self.d[PASS_END*STEPS]-dist)
                    width = (.74+.25*np.sin(.47*dist+side)+.19*np.sin(1.12*dist))*np.clip(taper/6,0,1)
                    rim = lane(side*w)+self.up[idx]*.023
                    uv = stripe_uv(dist,side*.38)
                    g.strip("Thaw_"+label,"Pass_slush",rim,rim-side*width[:,None]*lat,uv,flip=side>0)
                # Bridge the curved road to the old straight terrain segments.
                edge = center+side*half
                u = (np.arange(len(edge))%STEPS/STEPS)[:,None]
                k = np.arange(len(edge))//STEPS*STEPS
                chord = edge[k]*(1-u)+edge[np.minimum(k+STEPS,len(edge)-1)]*u
                g.strip("Seam_"+label,"Asphalt",edge,chord+side*.09*lat-.035*UP,flip=side<0)
            center = center+self.up[idx]*.015
            # A dash may straddle a material change or a mesh chunk boundary.
            phase = ((s-ENTRY)*STEPS)%6 if detailed else 0
            for i in range(-phase,len(center)-1,6):
                dash = slice(max(0,i),i+3)
                if i+2<=0:
                    continue
                points = center[dash]
                offset = lat[dash]*.085
                g.strip("Paint_"+label,paint,points-offset,points+offset,stripe_uv(dist[dash],0))

    def guardrail(self,g,side,start,end):
        sl = slice(start*STEPS,end*STEPS+1)
        lat = self.left[sl]*side
        edge = self.c[sl]+self.half[sl]*side+lat*.82
        group = "Armco_"+str(start)
        profile = [(0,.43),(-.09,.49),(-.09,.55),(0,.61),(-.09,.67),(-.09,.73),(0,.79)]
        for (x,z),(x1,z1) in zip(profile,profile[1:]):
            g.strip(group,"Steel",edge+x*lat+z*UP,edge+x1*lat+z1*UP,flip=side<0)
        g.boxes(group,"Steel",(edge+lat*.08+UP*.26)[::2],self.forward[sl][::2]*.14,
                self.left[sl][::2]*.16,UP*1.18)
        for height,mat,size in [(.83,"Graphite",.33),(.92,"Amber",.095)]:
            g.boxes(group,mat,(edge+UP*height-lat*(.04 if height<.9 else .08))[::6],
                    self.forward[sl][::6]*.16,self.left[sl][::6]*.065,UP*size)

    def tunnel(self,g):
        i,j = ENTRY*STEPS,EXIT*STEPS
        sl = slice(i,j+1)
        c,l = self.c[sl],self.left[sl]
        d = self.d[sl]-self.d[i]
        lights = []
        for side in (-1,1):
            a,b = c+side*self.half[sl],c+side*l*8.25
            g.strip("Gallery_floor","Concrete",a,b,flip=side<0)
            walk = c+side*l*6.65
            g.strip("Gallery_floor","Graphite",walk,walk+.24*UP,flip=side<0)
            g.strip("Gallery_floor","Concrete",walk+.24*UP,b+.24*UP,flip=side<0)
            for z, height, mat in [(0,.68,"Graphite"),(.68,.15,"Amber"),(.83,2.4,"Porcelain"),(3.23,.16,"Graphite")]:
                a = c+l*side*8.06+UP*z
                g.strip("Gallery_lining",mat,a,a+UP*height,flip=side<0)
            for z in np.arange(1.2,3.2,.46):
                a = c+l*side*8.05+UP*z
                g.strip("Gallery_lining","Steel",a,a+UP*.016,flip=side<0)
            for x,z in [(4.7,7.35),(5.3,7.06)]:
                a = c+l*side*x+UP*z
                g.strip("Conduit","Graphite",a,a+.10*UP,flip=side<0)
            anchors = (c+l*side*5+UP*7.08)[2::5]
            lights.extend(anchors[::2]-UP*.48)
            for mat,w,h,z in [("Graphite",.67,.32,0),("LED",.45,.08,-.18)]:
                g.boxes("Luminaires",mat,anchors+UP*z,self.forward[sl][2::5]*2.9,
                        l[2::5]*w,UP*h)
            g.boxes("Markers","Amber",(walk+.17*UP-side*l*.03)[::3],
                    self.forward[sl][::3]*.24,l[::3]*.06,UP*.09)

        # Elliptical soffit; centerline follows both horizontal and vertical bends.
        theta = np.linspace(0,np.pi,37)
        profile = [(8.16,-.12),(8.16,4.25)]
        profile.extend(zip(8.16*np.cos(theta[1:]),4.25+4.36*np.sin(theta[1:])))
        profile.append((-8.16,-.12))
        length = 0
        for (x,z),(x1,z1) in zip(profile,profile[1:]):
            length2 = length+np.hypot(x1-x,z1-z)
            uv = np.stack([np.stack([d,d],1)/3,np.tile([length,length2],(len(c),1))/3],2)
            a,b = c+l*x+UP*z,c+l*x1+UP*z1
            g.strip("Gallery_vault","Concrete",a,b,uv)
            length = length2
            for k in range(0,len(c),8):
                inward = unit(l[k]*x+UP*max(z-4.25,0))
                q = np.array([-.10,.10])[:,None]*self.forward[k+i]-.09*inward
                g.strip("Vault_ribs","Steel",a[k]+q,b[k]+q)

        for k,sign in [(i,-1),(j,1)]:
            outward = self.forward[k]*sign
            def point(x,z,depth=0):
                return self.c[k]+self.left[k]*x+UP*z+outward*depth

            for idx,((x,z),(x1,z1)) in enumerate(zip(profile,profile[1:])):
                inside = np.array([point(x,z),point(x1,z1)])
                outer = np.array([point(x*1.12,z+max(0,z-4.25)*.22),
                                  point(x1*1.12,z1+max(0,z1-4.25)*.22)])
                cap = np.array([point(x*1.12,12.8),point(x1*1.12,12.8)])
                g.strip("Portal_rim","Graphite",inside,inside+.59*outward)
                g.strip("Portal_rim","Steel",outer,outer+.59*outward)
                g.strip("Portal_rim","Concrete" if idx%3 else "Porcelain",
                        inside+.59*outward,outer+.59*outward,flip=sign>0)
                if abs(x-x1)>.001:
                    uv = np.stack([outer,cap],1)
                    uv = (uv-self.c[k])@np.stack((self.left[k],-UP),axis=1)/3
                    g.strip("Portal","Concrete",outer,cap,uv,flip=sign>0)
            for side in (-1,1):
                a = np.array([point(side*9.13,-1.5),point(side*12.9,-1.5)])
                g.strip("Portal","Concrete",a,a+UP*14.3,flip=side*sign<0)
                for h in range(6):
                    line = np.array([point(side*8.25,.15+.52*h,.62),point(side*9,.51+.52*h,.62)])
                    g.strip("Portal","Amber" if h%2 else "Joint",line,line+UP*.52,flip=side*sign<0)
            for z,mat in [(12.5,"Graphite"),(12.92,"Snow")]:
                g.boxes("Portal_cap",mat,[point(0,z)],self.forward[k]*2,self.left[k]*26,UP*.44)
            g.boxes("Portal_cap","Graphite",[point(0,10.93,.18)],self.forward[k]*.4,self.left[k]*6,UP*1.45)
            for side in (-1,1):
                x = side*1.8
                for direction in (-1,1):
                    a = np.array([point(x,10.55,.41),point(x+direction*.46,11.06,.41)])
                    g.strip("Portal_cap","LED",a,a+UP*.22,flip=sign*direction<0)
        return np.array(lights)
