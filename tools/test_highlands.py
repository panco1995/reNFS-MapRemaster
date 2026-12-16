"""Mesh checks independent of Blender and the Godot renderer."""
import unittest
import numpy as np

from highlands import subdivide, normals
from landscape import surroundings
from mesh import Geometry
from road import Road
from source import Alps


class HighlandsTest(unittest.TestCase):
    def test_shared_midpoint_and_open_edges(self):
        # The shared diagonal is much longer than the width of either facet.
        v = np.array([[0.,0,0],[70,0,1],[70,.04,1],[0,.04,0]])
        f = np.array([[0,1,2],[2,3,0]])
        p,tri,_ = subdivide(v,f,np.array([True,False]))
        self.assertEqual(len(p),9)
        for i,j in [(0,1),(1,2),(2,3),(3,0)]:
            self.assertTrue(np.any((p==(v[i]+v[j])*.5).all(1)))
        expected = np.tile(normals(v,f)[1],(4,1))
        self.assertTrue(((normals(p,tri)[1]*expected).sum(1)>0).all())

    def test_pass_terrain_and_clearance(self):
        source = Alps()
        road = Road(source.route(1))
        g = Geometry()
        surroundings(g,source,road,sample=True)
        for material in ("Schist","Rime","Snow"):
            mesh = np.concatenate(g.groups["Pass_relief"][material])
            self.assertTrue(np.isfinite(mesh).all())
            np.testing.assert_allclose(np.linalg.norm(mesh[:,:,3:6],axis=2),1,atol=1e-5)
        for name,instances in g.instances.items():
            if not instances:
                continue
            xy = np.array([item["translation"] for item in instances])[:,[0,2]]*[1,-1]
            distances = np.linalg.norm(xy[:,None]-road.c[None,:,:2],axis=2)
            gap = distances-np.linalg.norm(road.half[:,:2],axis=1)
            self.assertGreater(gap.min(),1.5,name)


if __name__ == "__main__":
    unittest.main()
