"""Read the Alps export without importing/re-saving the source assets."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "alps"
OUT = ROOT / "alps_remastered"
PREVIEW = ROOT / "previews"


@dataclass
class Part:
    name: str
    kind: str
    station: int
    side: str
    material: str = ""
    faces: list = field(default_factory=list)


class Alps:
    def __init__(self):
        vertices, uv, self.parts = [], [], []
        self.roads = defaultdict(list)
        with (SOURCE / "geometry.obj").open() as src:
            for line in src:
                if line.startswith("o "):
                    name = line[2:].strip()
                    match = re.match(r"([A-Za-z]+)(\d+)([LRC]?)", name)
                    kind, station, side = match.groups() if match else ("other", -1, "")
                    part = Part(name, kind, int(station), side)
                    self.parts.append(part)
                    if kind == "RD":
                        self.roads[part.station].append(part)
                elif line.startswith("v "):
                    vertices.append(tuple(map(float, line.split()[1:])))
                elif line.startswith("vt "):
                    uv.append(tuple(map(float, line.split()[1:3])))
                elif line.startswith("usemtl "):
                    part.material = line.split()[1]
                elif line.startswith("f "):
                    face = [tuple(int(i)-1 for i in v.split("/")[:2]) for v in line.split()[1:]]
                    assert len(face) == 3
                    part.faces.append(face)
        self.vertices = np.array(vertices)
        self.xyz = self.vertices[:, :3]
        self.uv = np.array(uv)
        for part in self.parts:
            part.faces = np.array(part.faces)

    def triangles(self, part):
        return self.xyz[part.faces[:, :, 0]]

    def sections(self, route, station):
        # Across the road, U changes while V stays constant. Weld only within
        # one chunk: names repeat on route 28, and hairpins can nearly touch.
        edges = defaultdict(set)
        for p in self.roads[station]:
            if f"({route} PRIMARY)" not in p.name:
                continue
            for face in p.faces:
                for (i, a), (j, b) in zip(face, np.roll(face, -1, axis=0)):
                    if self.uv[a, 1] == self.uv[b, 1]:
                        x, y = tuple(self.xyz[i]), tuple(self.xyz[j])
                        edges[x].add(y)
                        edges[y].add(x)
        rows = []
        while edges:
            start = next(x for x, others in edges.items() if len(others) == 1)
            row = [start]
            while True:
                more = edges.pop(row[-1]) & edges.keys()
                if not more:
                    break
                row.append(next(iter(more)))
            rows.append(np.array(row))
        return rows


    def route(self, route):
        chunks = [self.sections(route, s) for s in sorted(self.roads)]
        chunks = [rows for rows in chunks if rows]
        mid = lambda r: (r[0]+r[-1])/2
        # Seed at the end opposite the shared boundary with the second chunk.
        following = np.array([mid(r) for r in chunks[1]])
        prev = max(chunks[0], key=lambda r: np.linalg.norm(following-mid(r),axis=1).min())
        rows, gaps = [], []
        for chunk in chunks:
            for i in range(len(chunk)):
                k = min(range(len(chunk)), key=lambda j: np.linalg.norm(mid(chunk[j])-mid(prev)))
                row = chunk.pop(k)
                if i == 0 and rows:
                    gaps.append(np.linalg.norm(mid(row)-mid(prev)))
                else:
                    rows.append([row[0], row[-1]])
                prev = row
        bounds = np.array(rows)
        tangent = np.gradient(bounds.mean(axis=1), axis=0)
        flip = np.cross(tangent,bounds[:,0]-bounds[:,1])[:,2] < 0
        bounds[flip] = bounds[flip,::-1]
        print("Route",route,"cross sections",len(bounds),"max join error", max(gaps))
        assert max(gaps) < .01
        return bounds


def subdivide(bounds, steps=4):
    """Interpolating cubic Hermite; original cross sections stay exact."""
    delta = np.gradient(bounds,axis=0)
    t = np.arange(steps)[None,:,None,None]/steps
    a,b = bounds[:-1,None],bounds[1:,None]
    rows = a+(b-a)*(3-2*t)*t*t + (t*(1-t))*((1-t)*delta[:-1,None]-t*delta[1:,None])
    return np.concatenate([rows.reshape(-1,2,3),bounds[-1:]])


if __name__ == "__main__":
    a = Alps()
    for route in (1,28):
        b = a.route(route)
        c = b.mean(axis=1)
        print("endpoints",c[[0,-1]],"height",c[:,2].min(),c[:,2].max())
        print("width",np.percentile(np.linalg.norm(b[:,0]-b[:,1],axis=1), [0,50,100]))
        for pts in (b,subdivide(b)):
            d = np.linalg.norm(np.diff(pts.mean(axis=1),axis=0),axis=1)
            print("length",d.sum(),"spacing",d.min(),d.max())
