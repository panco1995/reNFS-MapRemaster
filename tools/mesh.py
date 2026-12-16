"""Small triangle/grid builder and self-contained glTF 2.0 binary writer."""
from collections import defaultdict
import json
import struct
import numpy as np

UP = np.array([0.,0.,1.])


def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def y_up(v):
    return np.stack((v[...,0],v[...,2],-v[...,1]),axis=-1)


class Geometry:
    def __init__(self):
        self.groups = defaultdict(lambda:defaultdict(list))
        self.instances = defaultdict(list)

    def triangles(self, group, mat, t, uv=None, normals=None, color=None):
        t = np.asarray(t)
        if uv is None:
            uv = np.broadcast_to([[0.,0.],[1.,0.],[0.,1.]],t.shape[:-1]+(2,))
        if normals is None:
            n = unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
            normals = np.broadcast_to(n[:,None],t.shape)
        if color is None:
            color = np.ones_like(t)
        self.groups[group][mat].append(np.concatenate([t,normals,uv,color],axis=2).astype("<f4"))

    def strip(self, group, mat, a, b, uv=None, color=None, flip=False, smooth=False):
        grid = np.stack((a,b),axis=1)
        i = np.arange(len(grid)-1)[:,None,None]*2 + np.array([[0,2,3],[0,3,1]])
        i = i.reshape(-1,3)
        if flip:
            i = i[:,::-1]
        if uv is None:
            u = np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
            uv = np.stack([np.stack([u,u],1),np.tile([0,1],(len(a),1))],2)
        n = None
        if smooth:
            normals = unit(np.cross(np.gradient(grid,axis=0),np.gradient(grid,axis=1)))
            n = normals.reshape(-1,3)[i] * (-1 if flip else 1)
        self.triangles(group,mat,grid.reshape(-1,3)[i],uv.reshape(-1,2)[i],n,
                       None if color is None else color.reshape(-1,3)[i])

    def boxes(self, group, mat, centers, x,y,z):
        basis = np.stack(np.broadcast_arrays(x,y,z,np.asarray(centers))[:3],axis=1)/2
        corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                            [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
        pts = np.asarray(centers)[:,None]+corners@basis
        sides = np.array([[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
        self.triangles(group,mat,pts[:,sides[:,[0,1,2,0,2,3]]].reshape(-1,3,3))

    def write(self, path, library, *, compact_indices=False):
        doc = {key:[] for key in ["nodes","meshes","accessors","bufferViews","materials","textures","images"]}
        doc.update(asset={"version":"2.0","generator":"Alps / terrain workshop"},scene=0)
        blob = bytearray()
        materials = {}
        image_indices = {}

        def view(data, **options):
            blob.extend(b"\0"*(-len(blob)%4))
            doc["bufferViews"].append(dict(buffer=0,byteOffset=len(blob),byteLength=len(data),**options))
            blob.extend(data)
            return len(doc["bufferViews"])-1

        def accessor(data):
            index = data.ndim==1
            # glTF reserves 0xffff for primitive restart. Keep larger primitives
            # at 32 bits and never quantize positions, UVs or normals.
            short = index and compact_indices and data.max()<65535
            dtype, component = ("<u2",5123) if short else ("<u4",5125) if index else ("<f4",5126)
            data = data.astype(dtype)
            assert np.isfinite(data).all()
            doc["accessors"].append(dict(bufferView=view(data.tobytes(),target=34963 if index else 34962),
                type="SCALAR" if index else "VEC"+str(data.shape[1]), componentType=component,
                count=len(data),min=data.reshape(len(data),-1).min(0).tolist(),
                max=data.reshape(len(data),-1).max(0).tolist()))
            return len(doc["accessors"])-1

        def material(name):
            if name not in materials:
                attrs, pbr, textures = library.get(name)
                item = dict(name=name,pbrMetallicRoughness=pbr.copy(),**attrs)
                if "extensions" in item:
                    doc["extensionsUsed"] = list(item["extensions"])
                for key,data in textures.items():
                    idx = image_index(name,key,data)
                    parent = item if key=="normalTexture" else item["pbrMetallicRoughness"]
                    parent[key] = {"index":idx}
                materials[name] = len(doc["materials"])
                doc["materials"].append(item)
            return materials[name]

        def image_index(name,key,data):
            # The dry and thaw zones share their 4K base colour image.
            signature = (key,data)
            if signature not in image_indices:
                idx = len(doc["images"])
                mime = "image/jpeg" if data.startswith(b"\xff\xd8") else "image/png"
                doc["images"].append(dict(name=name+"_"+key,bufferView=view(data),mimeType=mime))
                doc["textures"].append({"source":idx})
                image_indices[signature] = idx
            return image_indices[signature]

        total = 0
        for group, mats in self.groups.items():
            primitives = []
            for name, chunks in mats.items():
                t = np.concatenate(chunks)
                p = t[:,:,:3]
                valid = np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)>1e-7
                if not valid.any():
                    continue
                verts, indices = np.unique(t[valid].reshape(-1,11),axis=0,return_inverse=True)
                attrs = {"POSITION":accessor(y_up(verts[:,:3])),"NORMAL":accessor(y_up(verts[:,3:6])),
                         "TEXCOORD_0":accessor(verts[:,6:8])}
                if not np.all(verts[:,8:]==1):
                    attrs["COLOR_0"] = accessor(verts[:,8:])
                primitives.append(dict(attributes=attrs,indices=accessor(indices.flatten()),material=material(name)))
                total += int(valid.sum())
            if not primitives:
                continue
            for i, transform in enumerate(self.instances[group] or [{}]):
                doc["nodes"].append(dict(name=group if i==0 else f"{group}_{i}",mesh=len(doc["meshes"]),**transform))
            doc["meshes"].append(dict(name=group,primitives=primitives))
        doc.update(scenes=[dict(nodes=list(range(len(doc["nodes"]))))],buffers=[dict(byteLength=len(blob))])
        data = json.dumps(doc,separators=(",",":")).encode()
        data += b" "*(-len(data)%4)
        blob.extend(b"\0"*(-len(blob)%4))
        with path.open("wb") as dst:
            dst.write(struct.pack("<4sIII4s",b"glTF",2,28+len(data)+len(blob),len(data),b"JSON"))
            dst.write(data)
            dst.write(struct.pack("<I4s",len(blob),b"BIN\0"))
            dst.write(blob)
        print(path.name,total,"unique triangles,",len(doc["nodes"]),"nodes,",path.stat().st_size//1024,"KiB")
