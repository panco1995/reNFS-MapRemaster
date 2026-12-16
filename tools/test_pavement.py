"""Regression checks for the sample and full-map road exports."""
from io import BytesIO
import json
import struct
import unittest

import numpy as np
from PIL import Image

from mesh import Geometry
from road import EXIT, PASS_END, PASS_START, Road, STEPS
from source import Alps, OUT


class PavementTest(unittest.TestCase):
    def test_material_boundaries(self):
        road = Road(Alps().route(1))
        g = Geometry()
        road.build(g,1,352,504)
        # The same vertex must carry the same UV and colour at each longitudinal
        # join, including the change from dry tunnel to thawing snow.
        vertices = {}
        for group,mats in g.groups.items():
            if not group.startswith("Road_"):
                continue
            s = int(group.split("_")[-1])
            expected = "Asphalt"
            if PASS_START <= s < PASS_END:
                expected = "Pass_dry" if s < EXIT else "Pass_thaw"
            self.assertEqual(list(mats),[expected])
            if expected != "Asphalt":
                rows = np.concatenate(mats[expected]).reshape(-1,11)
                for p in rows:
                    key = tuple(p[:3])
                    value = tuple(p[6:])
                    self.assertEqual(vertices.setdefault(key,value),value)
        for section in road.bounds[PASS_START*STEPS:PASS_END*STEPS+1]:
            for pt in section:
                self.assertIn(tuple(pt.astype("f")),vertices)
        self.assertTrue(any(k.startswith("Thaw_") for k in g.groups))
        self.assertTrue(all(int(k.split("_")[-1])>=EXIT for k in g.groups if k.startswith("Thaw_")))

    def test_glb_materials_and_indices(self):
        for filename in ("Pass.glb","Alps.glb"):
            with self.subTest(model=filename), (OUT/filename).open("rb") as f:
                magic,version,total,size,kind = struct.unpack("<4sIII4s",f.read(20))
                self.assertEqual((magic,version,kind),(b"glTF",2,b"JSON"))
                self.assertEqual(total,(OUT/filename).stat().st_size)
                doc = json.loads(f.read(size))
                data_start = f.tell()+8

                def read_view(index):
                    view = doc["bufferViews"][index]
                    f.seek(data_start+view["byteOffset"])
                    return f.read(view["byteLength"])

                def image(texture):
                    source = doc["textures"][texture["index"]]["source"]
                    view = doc["images"][source]["bufferView"]
                    return Image.open(BytesIO(read_view(view)))

                for mesh in doc["meshes"]:
                    for primitive in mesh["primitives"]:
                        ix = doc["accessors"][primitive["indices"]]
                        pos = doc["accessors"][primitive["attributes"]["POSITION"]]
                        dtype = {5123:"<u2",5125:"<u4"}[ix["componentType"]]
                        values = np.frombuffer(read_view(ix["bufferView"]),dtype)
                        self.assertEqual(len(values),ix["count"])
                        self.assertLess(values.max(),pos["count"])
                        self.assertLess(values.max(),np.iinfo(dtype).max)

                mats = {m["name"]:m for m in doc["materials"]}
                dry,wet = [mats[k]["pbrMetallicRoughness"] for k in ("Pass_dry","Pass_thaw")]
                self.assertEqual(dry["baseColorTexture"],wet["baseColorTexture"])
                self.assertEqual(image(dry["baseColorTexture"]).size,(4096,4096))
                rough = [np.asarray(image(m["metallicRoughnessTexture"]).convert("L"))
                         for m in (dry,wet)]
                self.assertGreater(rough[0].mean()-rough[1].mean(),12)
                self.assertTrue(np.any(rough[1]<70))
                for name in ("Pass_slush","Pass_paint"):
                    self.assertEqual(mats[name]["alphaMode"],"MASK")
                    texture = image(mats[name]["pbrMetallicRoughness"]["baseColorTexture"])
                    self.assertEqual(texture.getchannel("A").getextrema(),(0,255))


if __name__=="__main__":
    unittest.main()
