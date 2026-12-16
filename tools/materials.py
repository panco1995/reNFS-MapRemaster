"""Deterministic, tileable surface maps; no downloads or external asset pack."""
from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from source import SOURCE


def png(image):
    stream = BytesIO()
    image.save(stream, format="PNG", compress_level=3)
    return stream.getvalue()


def pixels(x):
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def surface(name, size, seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size), dtype="f") / size

    def noise(n, stretch=1):
        # Resize a cyclically padded tile, then discard the padding.
        a = rng.standard_normal((n*stretch, n),dtype="f")
        src = Image.fromarray(np.pad(a, 2, mode="wrap"))
        return np.asarray(src.resize((size,size), Image.Resampling.BICUBIC,
                                     box=(2,2,n+2,n*stretch+2)))

    grain = rng.standard_normal(x.shape,dtype="f")
    broad = noise(4) + .55*noise(8) + .32*noise(16)
    grit = noise(64)*.5 + noise(128)*.4 + noise(256)*.3
    if name == "Asphalt":
        chips = noise(512)
        pits = np.maximum(0, -chips-.95)
        value = broad*4 + grit*7 + grain*10 + chips*10 - pits*18
        height = .14*grain + chips*.34 - pits*.55 + .2*grit
        base, rough = [67,70,74], 187 + broad*11 + grain*15
    elif name == "Gneiss":
        warp = .047*broad + .008*grit
        folds = np.sin(2*np.pi*(y*8 + x*2 + warp*3))
        stone = sum(np.abs(noise(n,2))*w for n,w in [(4,1),(8,.67),(16,.36),(32,.24),(64,.13),(128,.08)])
        ridge = np.tanh((stone-1.6)*2 + folds*.48)
        cracks = np.exp(-np.abs(noise(6,2)+grit*.06)*12)
        value = ridge*34 + folds*9 + grit*17 + grain*7 - cracks*42 + broad*8
        height = ridge*11 + stone*6 + grit*1.3 - cracks*3 + grain*.23
        base, rough = [112,112,115], 198 + grit*12
    elif name == "Snow":
        ripples = noise(16,4)
        value = broad*4 + grain*3 + grit*3 + ripples*2
        height = broad + .6*grit + .08*grain + ripples*.38
        base, rough = [218,230,239], 204 + broad*8
    else:
        joint = (np.minimum(x,1-x)<.002) | (np.minimum(y,1-y)<.002)
        anchors = (np.abs(x-.5)-.4)**2 + (np.abs(y-.5)-.4)**2 < .006**2
        marks = joint*27. + anchors*60.
        value = broad*6 + grit*6 + grain*6 + noise(128)*4 - marks
        height = .16*grain + grit*.5 - marks*.05
        base, rough = [147,145,139], 194 + broad*6
    color = pixels(value[:,:,None] + np.array(base,dtype="f"))
    dx,dy = [np.roll(height,-1,i)-np.roll(height,1,i) for i in (1,0)]
    normal = np.stack((-dx,dy,np.full_like(dx,3)),axis=2)
    normal /= np.linalg.norm(normal,axis=2,keepdims=True)
    return png(color), png(pixels(127.5+127.5*normal)), png(pixels(rough).convert("RGB"))


def sign(number):
    im = Image.new("RGB",(512,512),(247,247,239))
    draw = ImageDraw.Draw(im)
    draw.ellipse((4,4,507,507),outline=(188,23,28),width=44)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",260)
    except OSError:
        font = ImageFont.load_default(size=260)
    draw.text((256,252),str(number),anchor="mm",font=font,fill=(22,25,30))
    return png(im)


PALETTE = {
    "Paint": ("e4e2d6", .65, 0), "Amber": ("ffa02b", .32, .05),
    "Steel": ("9ba6af", .32, .72), "Graphite": ("353e47", .52, .45),
    "Joint": ("292e34", .86, 0), "Porcelain": ("d1d3cc", .33, .05),
    "LED": ("fff0c4", .2, 0), "Trunk": ("50382b", .98, 0),
    "Fir": ("193c36", .9, 0), "Spruce": ("315449", .9, 0),
    "Frost": ("ccdae3", .84, 0), "Red": ("d53825", .37, 0),
}


class Library:
    def __init__(self):
        self.maps = {}

    def get(self, name):
        if name in self.maps:
            return self.maps[name]
        attrs = {"doubleSided":True}
        pbr = {"metallicFactor":0, "roughnessFactor":.87}
        images = {}
        if name.startswith("Legacy_"):
            path = SOURCE/"textures"/(name[7:]+".png")
            if path.exists():
                images["baseColorTexture"] = path.read_bytes()
                if Image.open(path).convert("RGBA").getextrema()[3][0] < 255:
                    attrs.update(alphaMode="MASK",alphaCutoff=.45)
        elif name in ("Asphalt","Snow","Gneiss","Concrete"):
            maps = surface(name, 2048 if name=="Asphalt" else 1024, 17+len(name))
            images.update(zip(("baseColorTexture","normalTexture","metallicRoughnessTexture"),maps))
            pbr["roughnessFactor"] = 1
        elif name.startswith("Limit"):
            images["baseColorTexture"] = sign(name[-2:])
        else:
            rgb, rough, metal = PALETTE[name]
            pbr.update(baseColorFactor=[(v/255)**2.2 for v in bytes.fromhex(rgb)]+[1],
                       roughnessFactor=rough,metallicFactor=metal)
            if name=="LED":
                attrs.update(emissiveFactor=[1,.84,.55],extensions={"KHR_materials_emissive_strength":{"emissiveStrength":6}})
        self.maps[name] = attrs,pbr,images
        return self.maps[name]
