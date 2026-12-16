import numpy as np

from spill.camera import _hull
from spill.data import Pours


def test_hull_of_a_square_with_a_point_inside():
    pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]], float)
    assert len(_hull(pts)) == 4


def test_each_ball_adds_one_to_the_dot_map():
    p = Pours.__new__(Pours)
    p.map_shape = (60, 80)
    p.points = [np.array([[100.0, 80.0], [200.0, 120.0], [40.0, 30.0]])]
    assert abs(p.dot_map(0).sum() - 3.0) < 1e-4
