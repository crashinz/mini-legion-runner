"""Collision projection must preserve recorded pixels and exact map edges."""
import hashlib
from pathlib import Path
import unittest

import numpy as np

from legion.config import assets
from legion.navigation import project_walkable


FIXTURES=Path(__file__).parent/'fixtures'
# Full 780x1387 uint8 output hashes captured from the original untiled function
# before this change. Baseline navigation.py SHA256:
# 0b33cc73fa046df51a60a9e3c2fa4e3316ccf19c8cec89d42771e6ca5b6f347d
# Each uses the recorded fixture's first matrix and the corresponding bundled
# collision asset. These are fixed expectations, not another projection oracle.
RECORDED=(
    ('dim-mine','ed-van-first-cast-camera-step','matrix',
     '8eca39329d7f25b51531bb697ee6f9cd6b609379deaa0874dcf138ee6171e926'),
    ('rageabyss','ragmar-follower-rim','matrix',
     '4d02767202be4438c7b1d70987039a80f3b0f5c1cbd927b6523f67def07eb6c0'),
    ('snakebog','thalion-cone-leadin','matrix',
     '5c170c48f9b55f04d67c3364bc96f738d00718e37feba4685abeee20551e7cb4'),
    ('moonclaw','moonclaw-labregan-holdouts/kesytar','matrices',
     '63868085d935829b5aecc2d0d314ca319564cc6147fd40eda8037fea73a3fdb5'),
    ('labregan','moonclaw-labregan-holdouts/mekgineer','matrices',
     '4b1ebf9cac28614f7bf3b2e4fb2f4d532d1d6c5043e07b9d3f122976d253f334'))


class WalkableProjectionTests(unittest.TestCase):
    def test_recorded_projection_pixels_match_original_for_all_five_maps(self):
        for family,fixture,key,expected in RECORDED:
            with self.subTest(map=family):
                with np.load(FIXTURES/f'{fixture}.npz',allow_pickle=False) as data:
                    matrix=data[key]
                    if matrix.ndim==3:matrix=matrix[0]
                with np.load(assets()/'navigation'/f'{family}.npz',allow_pickle=False) as data:
                    result=project_walkable(data['walkable'].astype(bool),data['cell_size'],
                        data['world_size'],matrix,(780,1387))
                self.assertEqual(result.dtype,np.uint8)
                self.assertEqual(result.shape,(1387,780))
                self.assertEqual(hashlib.sha256(result.tobytes()).hexdigest(),expected)

    def test_tile_edges_and_partial_world_cells_have_hand_checked_pixels(self):
        grid=np.array([[1,0,1],[0,1,1],[1,1,0]],bool)
        matrix=np.array([[1,0,-1],[0,1,-1]],np.float32)
        # World columns [0,4), [4,8), [8,10); rows [0,64), [64,128),
        # [128,129). Translation leaves one blocked screen row/column first.
        full=np.zeros((259,14),np.uint8)
        full[1:65,1:5]=255
        full[1:65,9:11]=255
        full[65:129,5:11]=255
        full[129:130,1:9]=255
        for height in (127,128,129,130,259):
            with self.subTest(height=height):
                actual=project_walkable(grid,(4,64),(10,129),matrix,(14,height))
                np.testing.assert_array_equal(actual,full[:height])

    def test_negative_near_zero_and_strict_world_upper_bound_stay_blocked(self):
        grid=np.ones((2,2),bool)
        for offset,expected in ((-np.finfo(np.float32).tiny,0),(0.,255),
                                (np.nextafter(np.float32(15),np.float32(0)),255),(15.,0)):
            with self.subTest(offset=offset):
                matrix=np.array([[0,0,offset],[0,0,0]],np.float32)
                actual=project_walkable(grid,(10,10),(15,15),matrix,(3,129))
                np.testing.assert_array_equal(actual,np.full((129,3),expected,np.uint8))

    def test_grid_bounds_block_pixels_even_when_world_extent_is_larger(self):
        # Collision data covers only [0,2)x[0,2), despite a larger world.
        actual=project_walkable(np.ones((1,1),bool),(2,2),(100,100),np.eye(2,3),(4,129))
        expected=np.zeros((129,4),np.uint8);expected[:2,:2]=255
        np.testing.assert_array_equal(actual,expected)

    def test_float64_cell_size_is_not_rounded_to_float32(self):
        grid=np.array([[True,False]])
        matrix=np.array([[0,0,10],[0,0,0]],np.float32)
        # Exact float32 coordinate 10 lies just below this float64 cell edge.
        cells=np.array([10.0000001,1.],np.float64)
        actual=project_walkable(grid,cells,(20,1),matrix,(3,129))
        np.testing.assert_array_equal(actual,np.full((129,3),255,np.uint8))

    def test_float32_addition_order_preserves_subpixel_boundary(self):
        grid=np.array([[False,False,True,False]])
        matrix=np.array([[2**24,-2**24,.5],[0,0,0]],np.float64)
        # On x==y the large terms cancel before adding .5. Reassociation
        # would lose the translation, select cell zero, and block these pixels.
        actual=project_walkable(grid,(.25,1),(1,1),matrix,(3,3))
        expected=np.zeros((3,3),np.uint8);expected[range(3),range(3)]=255
        np.testing.assert_array_equal(actual,expected)

    def test_empty_grids_and_zero_sized_views_keep_shape_and_uint8(self):
        for shape,size in (((0,0),(31,129)),((2,0),(31,129)),((0,3),(31,129)),
                           ((3,4),(0,129)),((3,4),(31,0))):
            with self.subTest(grid=shape,size=size):
                actual=project_walkable(np.ones(shape,bool),(10,10),(15,15),np.eye(2,3),size)
                np.testing.assert_array_equal(actual,np.zeros(size[::-1],np.uint8))
                self.assertEqual(actual.dtype,np.uint8)


if __name__=='__main__':unittest.main()
