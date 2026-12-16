"""Continuous, edge-constrained rock and snow relief for the tunnel district."""
import numpy as np

from mesh import unit


_FIELD = np.random.default_rng(310).standard_normal((64,64,64))


def noise(p):
    """Smooth lattice field sampled in world space, shared across material seams."""
    cell = np.floor(p).astype(int)
    f = p-cell
    f = f*f*(3-2*f)
    value = np.zeros(len(p))
    for corner in np.ndindex(2,2,2):
        weight = np.where(corner,f,1-f).prod(axis=1)
        value += weight*_FIELD[tuple(((cell+corner)%64).T)]
    return value


def normals(v, faces):
    a,b,c = v[faces].transpose(1,0,2)
    face = unit(np.cross(b-a,c-a))
    n = np.zeros_like(v)
    for corner in faces.T:
        np.add.at(n,corner,face)
    return unit(n),face


def subdivide(v, faces, stone):
    # Split each edge only once, even at the rock/snow and left/right chunk seams.
    edges = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edge,inv,count = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    inv = inv.ravel()
    ab,bc,ca = (inv+len(v)).reshape(3,-1)
    a,b,c = faces.T
    children = np.concatenate([np.stack(row,axis=1) for row in
                               [(a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]])
    i,j = edge.T
    mid = (v[i]+v[j])*.5
    delta = v[j]-v[i]
    size = np.linalg.norm(delta,axis=1)
    n,parent = normals(v,faces)
    axis = unit(n[i]+n[j])
    curve = np.sum(delta*(n[j]-n[i]),axis=1)*.105
    # Do not move open edges against roads, portals or unmodified terrain.
    rocky = np.bincount(inv,weights=np.tile(stone,3)) == 2
    strata = (mid*[.105,-.072,.46]).sum(axis=1)
    field = noise(mid/[6,7,3])+.34*noise(mid/[1.9,2.3,1.1])
    ribs = np.abs(np.sin(strata+.51*field))
    relief = .64*field + 1.6*(ribs-.58)
    scale = np.where(rocky,np.minimum(1.85,size*.115),np.minimum(.19,size*.033))
    # Long, narrow source triangles can fold even with small edge-relative
    # offsets. Bound each shared midpoint by both parents' shortest altitudes.
    area2 = np.linalg.norm(np.cross(v[b]-v[a],v[c]-v[a]),axis=1)
    longest = size[inv].reshape(3,-1).max(0)
    limit = size*.16
    np.minimum.at(limit,inv,np.tile(.21*area2/np.maximum(longest,1e-8),3))
    offset = np.clip(curve+relief*scale,-limit,limit)
    mid[count==2] += (axis*offset[:,None])[count==2]
    vertices = np.vstack([v,mid])
    x,y,z = vertices[children].transpose(1,0,2)
    signed = (np.cross(y-x,z-x)*np.tile(parent,(4,1))).sum(1)
    if not np.all(signed>0):
        raise ValueError("Folded or degenerate face in pass relief")
    return vertices,children,np.tile(stone,4)


def highlands(g, patches, levels=4):
    triangles = np.concatenate([t for t,_ in patches])
    rock = np.concatenate([np.full(len(t),flag) for t,flag in patches])
    v,indices = np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    faces = indices.reshape(-1,3)
    for _ in range(levels):
        v,faces,rock = subdivide(v,faces,rock)
    n,flat = normals(v,faces)
    detail = noise(v/3.8)
    broad = noise(v/17)
    # Snow remains in sheltered hollows and settles on gentler, higher shelves.
    slope = n[:,2] + .05*n[:,0]
    cover = slope + np.clip((v[:,2]-155)/210,-.22,.29) + .095*detail + .06*broad
    # Interpolate the snowline inside triangles. Give transition faces the snow
    # material with a rock-coloured lower rim instead of a binary white cut.
    drift = np.clip((cover-.41)/.34,0,1)
    drift = drift*drift*(3-2*drift)
    cap = ~rock | (drift[faces].max(1)>.015)
    grain = (v*[.063,-.049,.325]).sum(axis=1)+.37*detail
    seam = np.exp(-8*np.abs(np.sin(grain)))
    tone = np.clip(.72+.18*broad+.10*detail-.27*seam,.21,1)
    stone_rgb = tone[:,None]*np.array([1,.97,.93])
    snow_rgb = np.clip(.94+.04*detail+.04*broad,.7,1)[:,None]*np.array([.98,1,1])
    for mask,mat in [(~cap,"Schist"),(cap & rock,"Rime"),(~rock,"Snow")]:
        if not mask.any():
            continue
        idx = faces[mask]
        t = v[idx]
        # Oblique projection plus a low-frequency UV warp avoids a visible tile grid.
        p = v.copy()
        p[:,:2] += (broad*1.2+.21*detail)[:,None]*[1,-.63]
        p[:,2] += .46*broad+.07*detail
        coords = p[idx]
        uv = np.empty((*idx.shape,2))
        axis = np.abs(flat[mask]).argmax(1)
        for k,plane in enumerate(((1,2),(0,2),(0,1))):
            uv[axis==k] = coords[axis==k][:,:,plane]
        uv /= [6,-6] if mat=="Snow" else [14,-12]
        smooth = n[idx]
        face = flat[mask,None]
        weight = .07 if mat=="Snow" else .31
        smooth = np.where((smooth*face).sum(2,keepdims=True)>.32,smooth,face)
        color = stone_rgb[idx] if mat=="Schist" else snow_rgb[idx]
        if mat=="Rime":
            frost = drift[idx][:,:,None]
            color = color*frost+stone_rgb[idx]*.34*(1-frost)
        g.triangles("Pass_relief",mat,t,uv,unit(smooth*(1-weight)+face*weight),color)
    return v[faces[~rock & (flat[:,2]>.33)]]


def skyline(g):
    """A northern bowl, open to the south so it never cuts across the rest of the course."""
    theta = np.linspace(-.72,np.pi+.72,401)
    ray = np.stack([np.cos(theta),np.sin(theta)],1)
    p = np.column_stack([ray*5,np.zeros(len(ray))])
    ridge = 630+122*noise(p)+66*noise(p*3)+16*noise(p*10)
    levels = np.linspace(0,1,31)
    xy = ray[:,None]*(1640+680*levels[:,None])
    z = -125+(ridge[:,None]+125)*levels
    v = np.dstack([xy,z]).reshape(-1,3)
    height = np.tile(levels,len(theta))
    band = noise(v/187)+.48*noise(v/72)+.2*noise(v/31)
    v[:,2] += 62*band*height
    v += [-220,-815,0]
    k = np.arange(len(v)).reshape(len(theta),-1)[:-1,:-1].ravel()
    stride = len(levels)
    faces = (k[:,None]+[0,1,stride,1,stride+1,stride]).reshape(-1,3)
    n,flat = normals(v,faces)
    snow = np.clip((n[:,2]+.00067*(v[:,2]-520)-.75+.12*band)*6,0,1)
    color = np.array([.32,.4,.52])+snow[:,None]*[.57,.52,.46]
    g.triangles("Northern_range","Haze",v[faces],normals=unit(n[faces]+flat[:,None]*.35),
                color=color[faces])
