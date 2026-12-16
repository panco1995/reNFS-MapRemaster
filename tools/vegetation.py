"""Grounded instances for the snow forest and roadside undergrowth."""
import numpy as np

from mesh import UP, unit, y_up
from road import STEPS


def bough(g, name, rng, root, theta, length, lift, snowy):
    axis = np.array([np.cos(theta),np.sin(theta),0])
    side = np.cross(UP,axis)
    u = np.linspace(0,1,5)[:,None]
    spine = root + length*(axis*u+UP*(lift*u-.15*np.sin(np.pi*u))
                           +side*rng.uniform(-.09,.09)*u**2)
    radius = min(.45,length*.34)
    for s in [-1,1]:
        edge = spine+radius*(side*s-UP*rng.uniform(.63,1.33))
        uv = np.stack([np.column_stack([u,np.full(len(u),v)]) for v in (.5,.5+.5*s)],1)
        g.strip(name,"Snowy_needles" if snowy else "Needles",spine,edge,uv,flip=s<0)


def fir(g, name, rng, distant=False):
    # Tapered trunk, separate angled whorls and a short upright leader.
    theta = np.linspace(0,np.pi*2,10)
    ring = np.stack([np.cos(theta),np.sin(theta),np.zeros(len(theta))],1)
    g.strip(name,"Trunk",ring*.19,ring*.021+10.4*UP)
    rows = 11 if distant else 21
    for layer in range(rows):
        f = layer/rows
        count = 5 if distant else int(10-4*f)
        for i in range(count):
            angle = (i+rng.uniform(-.22,.22))*2*np.pi/count+2.4*layer
            length = (2.22*(1-f)**.78+.2)*rng.uniform(.74,1.2)
            root = UP*(1.23+9.17*f+rng.uniform(-.17,.17))
            bough(g,name,rng,root,angle,length,rng.uniform(-.37,-.07)+f*.76,
                  rng.random()<.36+.45*f)
    for i in range(5):
        bough(g,name,rng,UP*10,1.26*i,.36,1.68,True)


def instance(g,name,pos,rng,scale):
    angle = rng.uniform(0,np.pi)
    g.instances[name].append(dict(translation=y_up(pos).tolist(),
                                  scale=np.broadcast_to(scale,(3,)).tolist(),
                                  rotation=[0,np.sin(angle),0,np.cos(angle)]))


def scree(g,name,rng):
    # Irregular fractured stones, set partly below ground.
    theta = np.linspace(0,np.pi*2,9)
    profile = np.stack([np.cos(theta),np.sin(theta),np.zeros(len(theta))],1)
    last = profile*.83-.35*UP
    for radius,height in [(1,.22),(.69,.59),(.01,.76)]:
        edge = profile*radius*rng.uniform(.66,1.17,(9,1))+UP*rng.uniform(height-.08,height+.08,(9,1))
        edge[-1] = edge[0]
        g.strip(name,"Schist",last,edge)
        last = edge


def thicket(g,name,rng):
    for i in range(12):
        bough(g,name,rng,UP*.08,2.4*i,rng.uniform(.33,.82),rng.uniform(.29,1.38),i%4==0)
    for _ in range(30):
        base = np.r_[rng.uniform(-.42,.42,2),-.09]
        lean = np.r_[rng.uniform(-.18,.18,2),0]
        stem = base+np.linspace(0,1,4)[:,None]*UP*rng.uniform(.28,.74)
        stem += lean*np.linspace(0,1,4)[:,None]**2
        g.strip(name,"Straw",stem,stem+np.linspace(.035,.001,4)[:,None]*unit(np.cross(UP,lean)))


def plant(g,road,ground):
    """Intersect the actual deformed snow slopes, never a guessed road elevation."""
    rng = np.random.default_rng(326)
    low = ground.min(1)
    high = ground.max(1)

    def surface(xy):
        ok = ((low[:,:2]<=xy)&(high[:,:2]>=xy)).all(axis=1)
        if not ok.any():
            return None
        a,b,c = ground[ok].transpose(1,0,2)
        axes = np.stack([(b-a)[:,:2],(c-a)[:,:2]],2)
        w = np.linalg.solve(axes,(xy-a[:,:2])[:,:,None])[:,:,0]
        inside = (w.min(1)>=0)&(w.sum(1)<=1)
        z = a[:,2]+w[:,0]*(b-a)[:,2]+w[:,1]*(c-a)[:,2]
        return np.r_[xy,z[inside].max()] if inside.any() else None

    trees = []
    for index in range(4):
        name = f"Winter_fir_{index}"
        far = index==3
        count = 0
        for _ in range(320):
            s = rng.integers(436*STEPS,469*STEPS)
            offset = rng.uniform(17,31) if far else rng.uniform(10.8,16.5)
            xy = (road.c[s]+road.left[s]*offset)[:2]
            if trees and np.linalg.norm(np.array(trees)-xy,axis=1).min()<2.65:
                continue
            pos = surface(xy)
            if pos is None or abs(pos[2]-road.c[s,2])>24:
                continue
            h = rng.uniform(.85,1.73) if not far else rng.uniform(1.45,2.44)
            width = h*rng.uniform(.74,1.12)
            instance(g,name,pos-UP*.34,rng,[width,h,width])
            trees.append(xy)
            count += 1
            if count >= (72 if far else 18):
                break
        if count:
            fir(g,name,rng,far)
    # Cluster rocks and low alpine scrub at the foot of the cut, away from asphalt.
    for _ in range(85):
        s = rng.integers(436*STEPS,469*STEPS)
        side = rng.choice([-1,1])
        center = road.c[s]+side*road.left[s]*rng.uniform(9.7,13.6)
        for i in range(rng.integers(2,6)):
            xy = center[:2]+rng.uniform(-.75,.75,2)
            pos = surface(xy)
            if pos is None or abs(pos[2]-road.c[s,2])>4:
                continue
            if i==0 and rng.random()<.68:
                instance(g,"Juniper",pos-UP*.08,rng,rng.uniform(.56,1.37))
            else:
                size = rng.uniform(.13,.69)
                instance(g,"Talus",pos,rng,[size,size*rng.uniform(.49,1.23),size*.82])
    for name,make in [("Talus",scree),("Juniper",thicket)]:
        if g.instances[name]:
            make(g,name,rng)
    assert len(trees)>40 and g.instances["Talus"] and g.instances["Juniper"]
    print("Grounded instances:",len(trees),"firs,",len(g.instances["Juniper"]),
          "shrubs,",len(g.instances["Talus"]),"stones")
