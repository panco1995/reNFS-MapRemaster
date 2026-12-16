"""Procedural road atlas. X spans both lanes and Y is distance along the road."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TILE_METRES = 36.0


def tile_noise(rng, width, height, cols, rows):
    grid = rng.standard_normal((rows,cols),dtype="f")
    src = Image.fromarray(np.pad(grid,2,mode="wrap"))
    return np.asarray(src.resize((width,height),Image.Resampling.BICUBIC,
                                 box=(2,2,cols+2,rows+2)))


def smooth(v):
    v = np.clip(v,0,1)
    return v*v*(3-2*v)


def fissures(size, rng):
    """Hairline offshoots, sealed joints and a few flush repair patches."""
    mask = Image.new("L",(size,size))
    pen = ImageDraw.Draw(mask)
    scale = size/4096

    def crack(start, end, width, shade, branch=True):
        a,b = np.array(start),np.array(end)
        points = np.stack([a,b])
        for level in range(6):
            delta = np.diff(points,axis=0)
            perp = delta[:,::-1]*[-1,1]
            mid = points[:-1]+.5*delta+perp*rng.uniform(-.2,.2,(len(delta),1))
            points = np.concatenate([np.stack([points[:-1],mid],1).reshape(-1,2),b[None]])
        pen.line([tuple(p*size) for p in points],shade,max(1,round(width*scale)),joint="curve")
        if branch:
            for k in rng.integers(9,55,4):
                v = (b-a)*rng.uniform(.05,.18)
                crack(points[k],points[k]+v+v[::-1]*[.85,-.35],width*.47,int(shade*.7),False)

    for y in (.13,.49,.82):
        x = rng.uniform(.10,.65)
        crack((x,y),(x+.26,y+.021),rng.uniform(4,9),196)
    for _ in range(14):
        x,y = rng.uniform([.04,.10],[.94,.81])
        crack((x,y),(x+rng.uniform(-.042,.042),y+rng.uniform(.03,.114)),rng.uniform(2,6),159)
    for x,y,w,h in [(.145,.311,.121,.046),(.72,.634,.154,.069)]:
        rect = tuple(int(v*size) for v in (x,y,x+w,y+h))
        pen.rounded_rectangle(rect,radius=int(.002*size),fill=59,outline=150,width=max(1,int(.002*size)))
    return np.asarray(mask.filter(ImageFilter.GaussianBlur(max(.35,.72*scale))),dtype="f")/255


def asphalt(size=4096):
    """Generate at full resolution in bands to limit peak working memory."""
    rng = np.random.default_rng(43105)
    # The same macro fields drive albedo, aggregate relief and water coverage.
    n = size//2
    x = ((np.arange(n,dtype="f")+.5)/n-.5)*12
    y = ((np.arange(n,dtype="f")+.5)/n)[:,None]
    def noise(cols,rows):
        return tile_noise(rng,n,n,cols,rows)

    grain = noise(865,1610)
    broad = noise(6,14)
    grit = noise(92,248)
    dust = noise(310,650)
    streak = noise(420,11)
    wear = np.zeros_like(grit)
    rubber = np.zeros_like(grit)
    for side in (-1,1):
        wander = .11*noise(1,4)[:,:1]+.15*np.sin((2*y+side)*np.pi)
        for offset in (-.83,.83):
            dx = x-(side*2.9+offset+wander)
            wear += np.exp(-np.square(dx/.37))
            tread = smooth((.134-np.abs(dx))/.048)*(.67+.33*np.cos(dx*128))
            rubber += tread*smooth(noise(4,8)*.6+.34)
    edge = smooth((np.abs(x)-4.7)/1.3)
    seals = fissures(n,rng)
    base = 76+6*broad+6*grit+5*dust+9*grain+3*streak
    base -= wear*(13+streak*3)+rubber*21+seals*51
    base += edge*(14+8*dust)
    # In the thaw zone only, broken patches of water collect toward the verge.
    wet = smooth(.56*broad+.19*grit+.14*dust+.43*edge+.27*wear+.15)
    wet *= smooth(np.minimum(y,1-y)*12)
    roughness = np.clip(199+grain*12+grit*7-wear*42-rubber*16-seals*79,100,230)
    relief = (.39*grain+.21*dust+.25*grit-1.4*seals)*(1-.21*wear)
    normal = []
    rough = []
    for water in (0,wet):
        h = relief*(1-.86*water)
        dx = np.roll(h,1,1)-np.roll(h,-1,1)
        dy = np.roll(h,-1,0)-np.roll(h,1,0)
        vec = np.stack((dx,dy*.55,np.full_like(h,3.3)),axis=2)
        vec /= np.linalg.norm(vec,axis=2,keepdims=True)
        normal.append(Image.fromarray((127.5+127.5*vec).astype("uint8")))
        gloss = roughness*(1-water)+water*48
        rough.append(Image.fromarray(gloss.astype("uint8")).resize((n//2,n//2),Image.Resampling.BOX))

    field = Image.fromarray(base).resize((size,size),Image.Resampling.BICUBIC)
    diffuse = Image.new("L",(size,size))
    for row in range(0,size,128):
        rows = min(128,size-row)
        chips = rng.standard_normal((rows,size),dtype="f")
        value = np.asarray(field.crop((0,row,size,row+rows))) + 11*chips-13*np.maximum(-chips-.86,0)
        diffuse.paste(Image.fromarray(np.clip(value,12,192).astype("uint8")),(0,row))
    return diffuse,normal,rough


def marking():
    rng = np.random.default_rng(289)
    x = np.linspace(-1,1,128,dtype="f")
    def noise(cols,rows):
        return tile_noise(rng,128,2048,cols,rows)
    chip = noise(19,315)+.52*noise(81,1600)
    fade = noise(3,38)
    boundary = 1-np.abs(x)-.044*chip-.053*fade
    coverage = smooth(boundary*14)*smooth((chip+.58*fade+1.86)*3)
    value = np.clip(203+14*chip+15*fade,99,236)
    return Image.fromarray(np.stack((value,value*.985,value*.9,coverage*255),axis=2).astype("uint8"))


def slush():
    rng = np.random.default_rng(143)
    x = np.linspace(0,1,256,dtype="f")
    def noise(cols,rows):
        return tile_noise(rng,256,2048,cols,rows)
    chunks = noise(17,144)
    grain = noise(119,1024)
    extent = .44+.19*noise(2,9)+.12*chunks+.068*grain
    cover = smooth((extent-x)*13)
    value = np.clip(184-93*x+22*chunks+19*grain,62,236)
    return Image.fromarray(np.stack([value*.94,value*.97,value,cover*255],axis=2).astype("uint8"))


def jpeg(image, quality):
    output = BytesIO()
    image.save(output,format="JPEG",quality=quality,subsampling=0,optimize=True)
    return output.getvalue()
