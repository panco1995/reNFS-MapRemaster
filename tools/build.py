"""Build the full track and matched before/after tunnel samples."""
import argparse
import json
from collections import Counter
from PIL import Image
import numpy as np

from landscape import surroundings
from materials import Library
from mesh import Geometry, y_up
from road import Road, STEPS, ENTRY, EXIT
from source import Alps, OUT, SOURCE, PREVIEW


def build(sample_only=False):
    OUT.mkdir(exist_ok=True)
    PREVIEW.mkdir(exist_ok=True)
    alps = Alps()
    lib = Library()
    main = Road(alps.route(1))
    secondary = Road(alps.route(28))
    original = Geometry()
    surroundings(original,alps,main,original=True,sample=True)
    original.write(OUT/"Before.glb",lib)
    for sample in ([True] if sample_only else [True,False]):
        g = Geometry()
        main.build(g,1,352 if sample else 0,504 if sample else None)
        if not sample:
            secondary.build(g,28)
        lights = main.tunnel(g)
        main.guardrail(g,-1,392,412)
        main.guardrail(g,1,393,412)
        main.guardrail(g,1,436,469)
        surroundings(g,alps,main,sample=sample)
        g.write(OUT/("Pass.glb" if sample else "Alps.glb"),lib,compact_indices=True)

    def serialize(road):
        return dict(bounds=y_up(road.bounds).round(5).tolist(),length=round(road.d[-1],3))

    data = dict(steps=STEPS,main=serialize(main),secondary=serialize(secondary),
                entry=ENTRY,exit=EXIT,lights=y_up(lights).round(4).tolist())
    (OUT/"routes.json").write_text(json.dumps(data,separators=(",",":")))
    textures = Counter(str(Image.open(p).size) for p in (SOURCE/"textures").glob("*.png"))
    info = dict(objects=dict(Counter(p.kind for p in alps.parts)),textures=textures,
                source_triangles=sum(len(p.faces) for p in alps.parts),
                material_faces=dict(sum((Counter({p.material:len(p.faces)}) for p in alps.parts),Counter())),
                sample_length=round(main.d[456*STEPS]-main.d[392*STEPS],2),
                gallery_length=round(main.d[EXIT*STEPS]-main.d[ENTRY*STEPS],2))
    (PREVIEW/"inventory.json").write_text(json.dumps(info,indent=2))
    print("Sample length:",info["sample_length"], "gallery:",info["gallery_length"])
    for name,road in [("main",main),("secondary",secondary)]:
        raw = road.bounds[::STEPS]
        np.savetxt(PREVIEW/(name+".csv"),np.column_stack((np.arange(len(raw)),road.d[::STEPS],
                   raw.mean(axis=1),raw.reshape(len(raw),6))),fmt="%.6f",delimiter=",",
                   header="station,distance,x,y,z,left_x,left_y,left_z,right_x,right_y,right_z",comments="")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-only",action="store_true")
    build(parser.parse_args().sample_only)
