"""Create the three FruitCropXL inputs from the public mature Grapevine3D ZIP."""

import argparse
from hashlib import md5
import json
from math import dist, fsum, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deeprootgen.statistics.root_grid_aggregation import aggregate_root_grid
from scripts.data.grapevine3d_grid import read_vine

ARCHIVE_MD5 = "cc8851cb2da3bc09c754b02a021c6318"
# cm, in FruitCropXL's along-row, across-row and elevation axes.
BOUNDARIES = (np.linspace(-65, 65, 5), np.linspace(-95, 95, 5), np.linspace(-150, 0, 6))
DIAMETER_CM = {"primary": 2.5, "secondary": 0.8, "tertiary": 0.35, "quaternary": 0.2}
DENSITY_G_CM3 = 0.35
SOIL = dict(
    waterSaturation=0.55,
    thetaR=0.1,
    bulkDensity=1.0,
    poreSizeCoef=1.5,
    airEntryCoef=0.035,
    saturatedConductivity=20.0,
    tortuosityCoef=2.5,
    Ncontent=15.1,
    fraction_NH4=0.2,
    fraction_NO3=0.8,
)
TREATMENTS = ("uniform", "vertical", "horizontal")


def segment_nodes(vines):
    """Adapt measured polyline pieces to the existing volume-weighted aggregator."""
    records = []
    for plant_id, vine in enumerate(vines, 1):
        for part in vine.segments:
            diameter = DIAMETER_CM[part.root_class]
            start_id = len(records) + 1
            for idx, (x, y, depth) in enumerate((part.start, part.end)):
                records.append(
                    dict(
                        node_id=start_id + idx,
                        parent_id=start_id if idx else -1,
                        plant_id=plant_id,
                        x=x,
                        y=y,
                        z=-depth,
                        order=idx,
                        length=dist(part.start, part.end) if idx else 0,
                        diameter=diameter,
                        root_tissue_density=DENSITY_G_CM3,
                        root_type="structural",
                    )
                )
    return pd.DataFrame(records)


def build_grid(vines, total_mg, fine_fraction):
    nodes = segment_nodes(vines)
    boundaries = pd.DataFrame(
        {axis: pd.Series(values) for axis, values in zip("xyz", BOUNDARIES)}
    )
    voxels, totals = aggregate_root_grid(nodes, boundaries, "geometric")
    # Equal contribution from each vine after clipping. Density cancels in these fractions.
    voxels["fStructuralRoot"] = voxels.structuralRootDM / voxels.totalStructuralRoot
    grid = voxels.groupby(["column", "row", "vertical_layer"], as_index=False).agg(
        dict(
            x="first",
            y="first",
            z="first",
            gridSize="first",
            gridWidthY="first",
            soildepth="first",
            fStructuralRoot="mean",
            structuralRootLength="mean",
            structuralRootDM="mean",
        )
    )
    grid = grid.sort_values(["vertical_layer", "column", "row"]).reset_index(drop=True)
    grid["vertical_layer"] -= 1
    grid["id"] = np.arange(2, len(grid) + 2)
    # A smooth absorptive-root proxy, with a broad upper-soil peak and a deep tail.
    depth = -grid.z
    fine = (depth + 15) * np.exp(-depth / 35 - np.hypot(grid.x / 65, grid.y / 75))
    grid["fFineRoot"] = fine / fine.sum()
    grid["totalFineRoot"] = total_mg * fine_fraction
    grid["totalStructuralRoot"] = total_mg * (1 - fine_fraction)
    grid["fineRootDM"] = grid.fFineRoot * grid.totalFineRoot
    grid["length"] = grid.structuralRootLength
    volume = grid.structuralRootDM / DENSITY_G_CM3
    grid["diameter"] = np.sqrt(
        np.divide(
            4 * volume, pi * grid.length, out=np.zeros(len(grid)), where=grid.length > 0
        )
    )
    grid["structuralRootDM"] = grid.fStructuralRoot * grid.totalStructuralRoot
    return grid.rename(columns={"gridWidthY": "gridWidth"}), totals


def build_tree(grid):
    """Connect adjacent cells to a shared collar by descending Manhattan distance."""
    cells = {(r.column, r.row, r.vertical_layer): r for r in grid.itertuples()}
    anchor = (1, 1, 0)
    collar = dict(id="collar", depthBelowCollarM=0.0)
    nodes, edges, bindings, parents = [collar], [], [], {}
    for key, row in cells.items():
        node = f"voxel-{row.id}"
        nodes.append(dict(id=node, depthBelowCollarM=-row.z / 100))
        bindings.append(dict(node=node, inputGridId=row.id))
        candidates = []
        for axis, coordinate in enumerate(key):
            if coordinate != anchor[axis]:
                parent_key = list(key)
                parent_key[axis] += 1 if coordinate < anchor[axis] else -1
                candidates.append(cells[tuple(parent_key)])
        if candidates:
            parent = max(candidates, key=lambda p: (p.fStructuralRoot, -p.id))
            parents[row.id] = parent.id
            parent_id = f"voxel-{parent.id}"
            start = (parent.x, parent.y, parent.z)
        else:
            parents[row.id] = 1
            parent_id = "collar"
            start = (0, 0, 0)
        # Demonstration resistance per edge length (MPa s mg^-1 m^-1).
        resistance = 0.001 * dist(start, (row.x, row.y, row.z)) / 100
        edges.append({"from": node, "to": parent_id, "resistanceMPaSPerMg": resistance})
    tree = dict(
        schemaVersion=1,
        provenance="Synthetic face-adjacent voxel tree with illustrative resistances",
        plants=[
            dict(
                plantNumber=1,
                fieldInstanceId=0,
                collarNode="collar",
                nodes=nodes,
                edges=edges,
                bindings=bindings,
            )
        ],
    )
    return tree, parents


def plot_biomass(grid, output):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for axes_row, label, column in zip(
        axes, ("Fine roots", "Structural roots"), ("fineRootDM", "structuralRootDM")
    ):
        depth, plan, radius = axes_row
        depth.barh(
            -grid.groupby("z")[column].sum().index,
            grid.groupby("z")[column].sum() / 1000,
            height=29,
        )
        depth.invert_yaxis()
        depth.set(xlabel="Dry mass (g)", ylabel="Depth (cm)", title=label)
        grouped = (
            grid.pivot_table(values=column, index="y", columns="x", aggfunc="sum")
            / 1000
        )
        image = plan.pcolormesh(
            BOUNDARIES[0], BOUNDARIES[1], grouped, cmap="YlGn", shading="flat"
        )
        plan.set(xlabel="Along row (cm)", ylabel="Across row (cm)", aspect="equal")
        fig.colorbar(image, ax=plan, label="Dry mass (g)")
        radial_edges = np.arange(0, 126, 25)
        radial_mass, _ = np.histogram(
            np.hypot(grid.x, grid.y), bins=radial_edges, weights=grid[column] / 1000
        )
        radius.bar(radial_edges[:-1], radial_mass, width=25, align="edge")
        radius.set(xlabel="Distance from trunk (cm)", ylabel="Dry mass (g)")
    fig.savefig(output / "grapevine-biomass.png", dpi=160)
    plt.close(fig)


def generate(archive, output, total_mg, fine_fraction):
    if md5(archive.read_bytes()).hexdigest() != ARCHIVE_MD5:
        raise ValueError("Expected DATA.zip from Zenodo 17637194")
    if not np.isfinite(total_mg) or total_mg <= 0 or not 0 < fine_fraction < 1:
        raise ValueError(
            "Specify a positive biomass and a fine fraction between zero and one"
        )
    with ZipFile(archive) as bundle, TemporaryDirectory() as temporary:
        files = sorted(
            name
            for name in bundle.namelist()
            if name.startswith("DATA/RSML_Files/") and name.endswith(".rsml")
        )
        vines = [read_vine(Path(bundle.extract(name, temporary))) for name in files]
    grid, totals = build_grid(vines, total_mg, fine_fraction)
    tree, parents = build_tree(grid)
    grid["parent"] = grid.id.map(parents)
    grid["plant_id"], grid["order"], grid["organ_type"] = 1, 1, "Grid"
    grid["gridX"], grid["gridY"] = grid.column - 2, grid.row - 2
    grid = grid.assign(**SOIL)
    fields = [
        "id",
        "plant_id",
        "parent",
        "vertical_layer",
        "order",
        "organ_type",
        "x",
        "y",
        "z",
        "gridSize",
        "gridWidth",
        "soildepth",
        "length",
        "diameter",
        "fineRootDM",
        "structuralRootDM",
        "totalFineRoot",
        "totalStructuralRoot",
        "fFineRoot",
        "fStructuralRoot",
        "waterPotential",
        *SOIL,
        "gridX",
        "gridY",
    ]
    anchor = grid.iloc[[0]].copy()
    anchor.loc[
        :,
        [
            "x",
            "y",
            "z",
            "length",
            "diameter",
            "fineRootDM",
            "structuralRootDM",
            "fFineRoot",
            "fStructuralRoot",
            "gridX",
            "gridY",
            "order",
        ],
    ] = 0
    anchor = anchor.assign(
        id=1, parent=-1, vertical_layer=-1, organ_type="0", waterPotential=-0.1
    )
    output.mkdir(parents=True, exist_ok=True)
    potentials = (
        -0.1,
        -0.6 + 0.125 * grid.vertical_layer,
        np.where(grid.y < 0, -0.6, -0.1),
    )
    for treatment, potential in zip(TREATMENTS, potentials):
        rows = pd.concat(
            [anchor, grid.assign(waterPotential=potential)], ignore_index=True
        )
        rows.to_csv(
            output / f"grapevine-axial-{treatment}.csv",
            columns=fields,
            index=False,
            float_format="%.15g",
        )
    (output / "grapevine-axial-tree.json").write_text(json.dumps(tree, indent=2) + "\n")
    totals.insert(1, "vine", [vine.vine_id for vine in vines])
    totals["sourceLengthCm"] = [
        fsum(dist(s.start, s.end) for s in vine.segments) for vine in vines
    ]
    totals = totals[
        ["vine", "sourceLengthCm", "totalRootLength", "totalStructuralRoot"]
    ].rename(
        columns={
            "totalRootLength": "retainedLengthCm",
            "totalStructuralRoot": "volumeProxyDryMassG",
        }
    )
    totals.to_csv(output / "source-voxel-totals.csv", index=False, float_format="%.9g")
    plot_biomass(grid, output)
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--total-mg", type=float, default=2_100_000)
    parser.add_argument("--fine-fraction", type=float, default=0.20)
    args = parser.parse_args()
    generate(args.archive, args.output, args.total_mg, args.fine_fraction)


if __name__ == "__main__":
    main()
