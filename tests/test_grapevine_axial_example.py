"""Check mass, coordinates and tree topology for the FruitCropXL example."""

from math import pi
from pathlib import Path

import pytest

from scripts.data.grapevine_axial_example import build_grid, build_tree
from scripts.data.grapevine3d_grid import Segment, Vine


def test_mature_segments_are_weighted_by_volume():
    segments = (
        Segment((-60, -20, 15), (-40, -20, 15), "primary"),
        Segment((40, -20, 15), (60, -20, 15), "secondary"),
    )
    vine = Vine("mature", "example", "5C", Path("example.rsml"), (0, 0, 0), segments)
    grid, totals = build_grid([vine], 2_100_000, 0.2)
    structural = grid[grid.structuralRootDM > 0]
    assert len(grid) == 80
    assert len(structural) == 2
    assert structural.iloc[0].structuralRootDM / structural.iloc[
        1
    ].structuralRootDM == pytest.approx((2.5 / 0.8) ** 2)
    expected_raw_mass_g = 20 * pi * (2.5**2 + 0.8**2) / 4 * 0.35
    assert totals.totalRootDM.iloc[0] == pytest.approx(expected_raw_mass_g)
    assert grid.fineRootDM.sum() == pytest.approx(420_000)
    assert grid.structuralRootDM.sum() == pytest.approx(1_680_000)

    tree, parents = build_tree(grid)
    plant = tree["plants"][0]
    assert len(plant["edges"]) == 80
    assert {b["inputGridId"] for b in plant["bindings"]} == set(grid.id)
    cells = grid.set_index("id")
    for cell, parent in parents.items():
        if parent != 1:
            assert (
                sum(
                    cells.loc[cell, ["x", "y", "z"]]
                    != cells.loc[parent, ["x", "y", "z"]]
                )
                == 1
            )
        visited = set()
        while cell != 1:
            assert cell not in visited
            visited.add(cell)
            cell = parents[cell]
