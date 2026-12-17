import numpy as np
import torch

from lip import rule
from lip.data import heat_maps
from lip.geometry import AIM, CROP, PLANNED, locate, offset, views
from lip.net import LipNet, soft_argmax


def test_a_point_seen_by_both_cameras_is_found_again():
    vs = views()
    for p in (AIM, AIM + [0.006, -0.004, 0.003], AIM + [-0.01, 0.01, -0.02]):
        found = locate({k: v.px(p) for k, v in vs.items()}, vs)
        assert np.linalg.norm(found - p) < 1e-9


def test_the_aim_is_in_the_middle_of_both_windows():
    for v in views().values():
        assert np.allclose(v.px(AIM), CROP / 2, atol=1.0)


def test_a_lip_at_its_planned_place_has_no_offset():
    rim = np.array([0.45, 0.0, 0.35])
    assert np.allclose(offset(rim + PLANNED, rim), 0.0)


def test_the_soft_argmax_of_a_target_map_is_the_point():
    pts = torch.tensor([[[40.3, 77.8], [91.0, 12.5]]])
    maps = heat_maps(pts, 64)
    assert torch.allclose(maps.sum(dim=(-2, -1)), torch.ones(1, 2))
    found, _ = soft_argmax(torch.log(maps.clamp_min(1e-30)))
    assert torch.allclose(found, pts, atol=0.05)


def test_the_network_gives_two_maps_of_half_size():
    assert LipNet()(torch.zeros(2, 3, CROP, CROP)).shape == (2, 2, CROP // 2, CROP // 2)


def test_the_template_rule_finds_a_drawn_square():
    img = np.zeros((CROP, CROP, 3), np.uint8)
    img[50:60, 70:80] = 255
    pts = np.array([[[75.0, 55.0], [75.0, 55.0]]])
    found = rule.find(img, rule.templates(img[None], pts))
    assert np.allclose(found, [[75, 55], [75, 55]], atol=0.6)
