import torch

from detector.target import assign_targets


def test_single_box_maps_to_its_centre_cell():
    boxes = torch.tensor([[10.0, 10.0, 30.0, 30.0]])  # centre (20, 20) -> cell (2, 2) at stride 8
    labels = torch.tensor([3])
    at = assign_targets([(boxes, labels)], grid_h=16, grid_w=16, stride=8)
    assert int(at.pos.sum()) == 1
    assert bool(at.pos[0, 2, 2])
    assert int(at.cls[0, 2, 2]) == 3
    assert torch.allclose(at.box[0, 2, 2], boxes[0])


def test_smaller_box_wins_cell_collision():
    # both centres fall in cell (2, 2); the smaller box should claim it
    big = [12.0, 12.0, 28.0, 28.0]  # centre 20,20 area 256
    small = [17.0, 17.0, 23.0, 23.0]  # centre 20,20 area 36
    boxes = torch.tensor([big, small])
    labels = torch.tensor([1, 7])
    at = assign_targets([(boxes, labels)], 16, 16, 8)
    assert int(at.pos.sum()) == 1
    assert int(at.cls[0, 2, 2]) == 7  # the small box's label


def test_empty_targets_give_no_positives():
    at = assign_targets([(torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))], 16, 16, 8)
    assert int(at.pos.sum()) == 0
    assert (at.cls == -1).all()
