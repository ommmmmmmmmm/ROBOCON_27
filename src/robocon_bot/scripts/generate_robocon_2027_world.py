#!/usr/bin/env python3
"""Generate 1:1 scale ABU Robocon 2027 ('The Pursuit of Mustika Nusantara') Gazebo SDF world."""

import math
from pathlib import Path


# Exact Section 14 RGB (0-255 -> 0-1) materials
def rgb(r: int, g: int, b: int) -> str:
    return f"{r / 255.0:.4f} {g / 255.0:.4f} {b / 255.0:.4f} 1"


COLORS = {
    "ground_red": rgb(240, 210, 210),
    "ground_blue": rgb(170, 210, 230),
    "shared_cream": rgb(245, 240, 200),
    "zone_red": rgb(223, 34, 34),
    "zone_blue": rgb(50, 0, 255),
    "pillar_brown": rgb(100, 62, 0),
    "l1_red": rgb(235, 180, 160),
    "l1_blue": rgb(150, 215, 220),
    "ramp_red": rgb(200, 150, 140),
    "ramp_blue": rgb(130, 180, 200),
    "spot_green": rgb(40, 100, 50),
    "transfer_red": rgb(245, 170, 60),
    "transfer_blue": rgb(60, 170, 245),
    "gray_struct": rgb(190, 190, 185),
    "checker_dark": rgb(175, 175, 170),
    "cardboard": rgb(185, 145, 100),
    "mustika_yellow": rgb(245, 195, 25),
    "mustika_blue": rgb(20, 95, 185),
}


def mat_xml(color_str: str) -> str:
    return (
        "<material>"
        f"<ambient>{color_str}</ambient>"
        f"<diffuse>{color_str}</diffuse>"
        "<specular>0.12 0.12 0.12 1</specular>"
        "</material>"
    )


def box_visual_collision(
    name: str,
    pose: tuple[float, float, float, float, float, float],
    size: tuple[float, float, float],
    color_str: str,
    with_collision: bool = True,
    mu: float = 0.8,
) -> str:
    px, py, pz, r, p, y = pose
    sx, sy, sz = size
    pose_str = f"{px:.5f} {py:.5f} {pz:.5f} {r:.5f} {p:.5f} {y:.5f}"
    col = ""
    if with_collision:
        col = f"""
        <collision name="{name}_col">
          <pose>{pose_str}</pose>
          <geometry><box><size>{sx:.5f} {sy:.5f} {sz:.5f}</size></box></geometry>
          <surface>
            <friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction>
          </surface>
        </collision>"""
    vis = f"""
        <visual name="{name}_vis">
          <pose>{pose_str}</pose>
          <geometry><box><size>{sx:.5f} {sy:.5f} {sz:.5f}</size></box></geometry>
          {mat_xml(color_str)}
        </visual>"""
    return col + vis


def pillar_model(name: str, x: float, y: float, base_z: float, height: float) -> str:
    """Cylindrical pillar (Ø270mm) with concave receptacle (Ø180mm, depth 100mm) at top."""
    outer_r = 0.135
    inner_r = 0.090
    cup_depth = 0.100
    solid_h = height - cup_depth
    wall_thick = outer_r - inner_r
    ring_r = (outer_r + inner_r) / 2.0

    parts = []
    # Lower solid shaft
    parts.append(f"""
        <collision name="{name}_base_col">
          <pose>0 0 {solid_h / 2.0:.5f} 0 0 0</pose>
          <geometry><cylinder><radius>{outer_r:.5f}</radius><length>{solid_h:.5f}</length></cylinder></geometry>
          <surface>
            <friction><ode><mu>0.6</mu><mu2>0.6</mu2></ode></friction>
          </surface>
        </collision>
        <visual name="{name}_base_vis">
          <pose>0 0 {solid_h / 2.0:.5f} 0 0 0</pose>
          <geometry><cylinder><radius>{outer_r:.5f}</radius><length>{solid_h:.5f}</length></cylinder></geometry>
          {mat_xml(COLORS["pillar_brown"])}
        </visual>""")

    # Upper hollow rim composed of 16 segments so the Mustika ball physically seats inside
    n_seg = 16
    seg_w = 2.0 * math.pi * ring_r / n_seg * 1.05
    rim_z = solid_h + cup_depth / 2.0
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        cx = ring_r * math.cos(ang)
        cy = ring_r * math.sin(ang)
        parts.append(
            box_visual_collision(
                f"{name}_rim_{i}",
                (cx, cy, rim_z, 0.0, 0.0, ang),
                (wall_thick, seg_w, cup_depth),
                COLORS["pillar_brown"],
                with_collision=True,
                mu=0.6,
            )
        )

    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x:.5f} {y:.5f} {base_z:.5f} 0 0 0</pose>
      <link name="link">
        {''.join(parts)}
      </link>
    </model>"""


def ramp_model(name: str, x_center: float, y_top: float, y_bottom: float, width: float, height: float, color_str: str) -> str:
    """Solid sloped ramp connecting Ground (y_bottom, z=0) to Transfer Area (y_top, z=height)."""
    run = abs(y_bottom - y_top)  # 3.50 m
    theta = math.atan2(height, run)
    hyp = math.hypot(run, height)
    thick = 0.03
    y_mid = (y_top + y_bottom) / 2.0
    # Box rotated by -theta around X so top surface goes from (y_top, height) down to (y_bottom, 0)
    z_mid = height / 2.0 - (thick / 2.0) * math.cos(theta)
    y_shift = -(thick / 2.0) * math.sin(theta)

    # Add solid triangular-approx stepped under-support blocks purely for clean side visuals
    under_parts = []
    n_under = 6
    for i in range(n_under):
        frac = (i + 0.5) / n_under
        uy = y_top + frac * (y_bottom - y_top)
        uh = height * (1.0 - frac) - 0.015
        if uh > 0.02:
            under_parts.append(
                box_visual_collision(
                    f"{name}_under_{i}",
                    (0.0, uy - y_mid, uh / 2.0, 0.0, 0.0, 0.0),
                    (width * 0.99, run / n_under, uh),
                    color_str,
                    with_collision=False,
                )
            )

    slope_part = box_visual_collision(
        f"{name}_slope",
        (0.0, y_shift, z_mid, -theta, 0.0, 0.0),
        (width, hyp, thick),
        color_str,
        with_collision=True,
        mu=1.0,
    )

    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x_center:.5f} {y_mid:.5f} 0 0 0 0</pose>
      <link name="link">
        {slope_part}
        {''.join(under_parts)}
      </link>
    </model>"""


def earth_block_model(name: str, x: float, y: float, z: float, team_color: str) -> str:
    """350mm cube Earth Block (0.60 kg) with team color accent stripe."""
    s = 0.35
    m = 0.60
    inertia = m * (s * s) / 6.0
    return f"""
    <model name="{name}">
      <pose>{x:.5f} {y:.5f} {z:.5f} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{m}</mass>
          <inertia>
            <ixx>{inertia:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>{inertia:.6f}</iyy><iyz>0</iyz><izz>{inertia:.6f}</izz>
          </inertia>
        </inertial>
        <collision name="col">
          <geometry><box><size>{s} {s} {s}</size></box></geometry>
          <surface><friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction></surface>
        </collision>
        <visual name="body_vis">
          <geometry><box><size>{s} {s} {s}</size></box></geometry>
          {mat_xml(COLORS["cardboard"])}
        </visual>
        <visual name="stripe_vis">
          <geometry><box><size>{s + 0.002} {s + 0.002} 0.07</size></box></geometry>
          {mat_xml(team_color)}
        </visual>
      </link>
    </model>"""


def sky_block_model(name: str, x: float, y: float, z: float, yaw: float) -> str:
    """200mm cube Sky Block (0.22 kg), Red on +X half and Blue on -X half."""
    s = 0.20
    m = 0.22
    inertia = m * (s * s) / 6.0
    return f"""
    <model name="{name}">
      <pose>{x:.5f} {y:.5f} {z:.5f} 0 0 {yaw:.5f}</pose>
      <link name="link">
        <inertial>
          <mass>{m}</mass>
          <inertia>
            <ixx>{inertia:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>{inertia:.6f}</iyy><iyz>0</iyz><izz>{inertia:.6f}</izz>
          </inertia>
        </inertial>
        <collision name="col">
          <geometry><box><size>{s} {s} {s}</size></box></geometry>
          <surface><friction><ode><mu>0.7</mu><mu2>0.7</mu2></ode></friction></surface>
        </collision>
        <visual name="red_half_vis">
          <pose>{s / 4.0:.5f} 0 0 0 0 0</pose>
          <geometry><box><size>{s / 2.0:.5f} {s} {s}</size></box></geometry>
          {mat_xml(COLORS["zone_red"])}
        </visual>
        <visual name="blue_half_vis">
          <pose>{-s / 4.0:.5f} 0 0 0 0 0</pose>
          <geometry><box><size>{s / 2.0:.5f} {s} {s}</size></box></geometry>
          {mat_xml(COLORS["zone_blue"])}
        </visual>
      </link>
    </model>"""


def mustika_model(x: float, y: float, z: float) -> str:
    """Mustika sphere (Mikasa V300W volleyball, Ø210mm, 0.27 kg)."""
    r = 0.105
    m = 0.27
    inertia = 0.4 * m * r * r
    return f"""
    <model name="mustika">
      <pose>{x:.5f} {y:.5f} {z:.5f} 0 0 0</pose>
      <link name="link">
        <inertial>
          <mass>{m}</mass>
          <inertia>
            <ixx>{inertia:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>{inertia:.6f}</iyy><iyz>0</iyz><izz>{inertia:.6f}</izz>
          </inertia>
        </inertial>
        <collision name="col">
          <geometry><sphere><radius>{r}</radius></sphere></geometry>
          <surface>
            <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
            <bounce><restitution_coefficient>0.3</restitution_coefficient></bounce>
          </surface>
        </collision>
        <visual name="yellow_vis">
          <geometry><sphere><radius>{r}</radius></sphere></geometry>
          {mat_xml(COLORS["mustika_yellow"])}
        </visual>
        <visual name="band_vis">
          <geometry><cylinder><radius>{r + 0.001:.4f}</radius><length>0.06</length></cylinder></geometry>
          {mat_xml(COLORS["mustika_blue"])}
        </visual>
      </link>
    </model>"""


def build_world() -> str:
    static_parts: list[str] = []

    # 1. Ground Area floor (11m x 11m, top surface at z = 0)
    floor_t = 0.04
    static_parts.append(box_visual_collision("ground_red", (-2.75, 0.0, -floor_t / 2, 0, 0, 0), (5.5, 11.0, floor_t), COLORS["ground_red"], mu=1.0))
    static_parts.append(box_visual_collision("ground_blue", (2.75, 0.0, -floor_t / 2, 0, 0, 0), (5.5, 11.0, floor_t), COLORS["ground_blue"], mu=1.0))

    # 2. Outer Game Field Boundary (11m x 11m interior, 0.10m high, 0.05m thick)
    wall_h = 0.10
    wall_t = 0.05
    static_parts.append(box_visual_collision("boundary_north", (0.0, 5.5 + wall_t / 2, wall_h / 2, 0, 0, 0), (11.0 + 2 * wall_t, wall_t, wall_h), COLORS["pillar_brown"]))
    static_parts.append(box_visual_collision("boundary_south", (0.0, -5.5 - wall_t / 2, wall_h / 2, 0, 0, 0), (11.0 + 2 * wall_t, wall_t, wall_h), COLORS["pillar_brown"]))
    static_parts.append(box_visual_collision("boundary_west", (-5.5 - wall_t / 2, 0.0, wall_h / 2, 0, 0, 0), (wall_t, 11.0, wall_h), COLORS["pillar_brown"]))
    static_parts.append(box_visual_collision("boundary_east", (5.5 + wall_t / 2, 0.0, wall_h / 2, 0, 0, 0), (wall_t, 11.0, wall_h), COLORS["pillar_brown"]))

    # 3. Ground markings (visual decals slightly raised 0.001m so no z-fighting)
    pad_t = 0.002
    pz = pad_t / 2.0

    # Start/Retry Zones (700 x 700 mm)
    static_parts.append(box_visual_collision("start_red_1", (-5.15, -5.15, pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_red"], with_collision=False))
    static_parts.append(box_visual_collision("start_red_2", (-4.35, -5.15, pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_red"], with_collision=False))
    static_parts.append(box_visual_collision("start_blue_1", (5.15, -5.15, pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_blue"], with_collision=False))
    static_parts.append(box_visual_collision("start_blue_2", (4.35, -5.15, pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_blue"], with_collision=False))

    # Storage Areas (2000 x 1000 mm)
    static_parts.append(box_visual_collision("storage_red", (-4.50, 5.00, pz, 0, 0, 0), (2.00, 1.00, pad_t), COLORS["zone_red"], with_collision=False))
    static_parts.append(box_visual_collision("storage_blue", (4.50, 5.00, pz, 0, 0, 0), (2.00, 1.00, pad_t), COLORS["zone_blue"], with_collision=False))

    # Ground Shared Area - Sky Blocks (1200 x 1200 mm centered at (0, -4.30))
    gsa_y = -4.30
    static_parts.append(box_visual_collision("ground_shared_border", (0.0, gsa_y, pz, 0, 0, 0), (1.20, 1.20, pad_t), COLORS["gray_struct"], with_collision=False))
    for r in range(5):
        for c in range(5):
            cx = (c - 2) * 0.20
            cy = gsa_y + (2 - r) * 0.20
            if r == 2 and c == 2:
                cell_col = COLORS["pillar_brown"]
            elif (r + c) % 2 == 0:
                cell_col = COLORS["shared_cream"]
            else:
                cell_col = COLORS["checker_dark"]
            static_parts.append(box_visual_collision(f"gsa_cell_{r}_{c}", (cx, cy, pz + 0.001, 0, 0, 0), (0.195, 0.195, pad_t), cell_col, with_collision=False))

    # Ground Shared Area - Mustika Pillar zone (1000 x 1000 mm centered at (0, +4.25))
    mustika_y = 4.25
    static_parts.append(box_visual_collision("mustika_shared_pad", (0.0, mustika_y, pz, 0, 0, 0), (1.00, 1.00, pad_t), COLORS["gray_struct"], with_collision=False))

    # Ground Center Divider Fence (X = 0, skipping shared zones)
    for idx, (y0, y1) in enumerate([(-5.50, -4.90), (-3.70, -3.00), (3.00, 3.75), (4.75, 5.50)]):
        seg_len = y1 - y0
        static_parts.append(box_visual_collision(f"ground_divider_{idx}", (0.0, (y0 + y1) / 2, wall_h / 2, 0, 0, 0), (wall_t, seg_len, wall_h), COLORS["pillar_brown"]))

    # 4. Level 1 Platform (6000 x 6000 mm, height 600 mm)
    l1_h = 0.60
    static_parts.append(box_visual_collision("l1_red", (-1.50, 0.0, l1_h / 2, 0, 0, 0), (3.00, 6.00, l1_h), COLORS["l1_red"], mu=1.0))
    static_parts.append(box_visual_collision("l1_blue", (1.50, 0.0, l1_h / 2, 0, 0, 0), (3.00, 6.00, l1_h), COLORS["l1_blue"], mu=1.0))
    # L1 Side Wall visual trim (gray 190-190-185 on front/back/left/right vertical faces)
    trim_t = 0.004
    static_parts.append(box_visual_collision("l1_wall_front", (0.0, -3.00 - trim_t / 2, l1_h / 2, 0, 0, 0), (6.00, trim_t, l1_h), COLORS["gray_struct"], with_collision=False))
    static_parts.append(box_visual_collision("l1_wall_back", (0.0, 3.00 + trim_t / 2, l1_h / 2, 0, 0, 0), (6.00, trim_t, l1_h), COLORS["gray_struct"], with_collision=False))
    static_parts.append(box_visual_collision("l1_wall_left", (-3.00 - trim_t / 2, 0.0, l1_h / 2, 0, 0, 0), (trim_t, 6.00, l1_h), COLORS["gray_struct"], with_collision=False))
    static_parts.append(box_visual_collision("l1_wall_right", (3.00 + trim_t / 2, 0.0, l1_h / 2, 0, 0, 0), (trim_t, 6.00, l1_h), COLORS["gray_struct"], with_collision=False))

    # L1 Shared Area pads (1000 x 750 mm at front and back center)
    l1_pz = l1_h + pad_t / 2.0
    static_parts.append(box_visual_collision("l1_shared_front", (0.0, -2.625, l1_pz, 0, 0, 0), (1.00, 0.75, pad_t), COLORS["shared_cream"], with_collision=False))
    static_parts.append(box_visual_collision("l1_shared_back", (0.0, 2.625, l1_pz, 0, 0, 0), (1.00, 0.75, pad_t), COLORS["shared_cream"], with_collision=False))

    # L1 Retry Zones (700 x 700 mm)
    static_parts.append(box_visual_collision("l1_retry_red", (-1.95, 2.65, l1_pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_red"], with_collision=False))
    static_parts.append(box_visual_collision("l1_retry_blue", (1.95, 2.65, l1_pz, 0, 0, 0), (0.70, 0.70, pad_t), COLORS["zone_blue"], with_collision=False))

    # L1 Building Spots (6 x 500 x 500 mm)
    l1_spots = [
        ("spot_l1_red_front", -2.75, -2.75),
        ("spot_l1_red_back", -2.75, 2.75),
        ("spot_l1_blue_front", 2.75, -2.75),
        ("spot_l1_blue_back", 2.75, 2.75),
        ("spot_l1_shared_front", 0.0, -2.75),
        ("spot_l1_shared_back", 0.0, 2.75),
    ]
    for sname, sx, sy in l1_spots:
        static_parts.append(box_visual_collision(sname, (sx, sy, l1_pz + 0.001, 0, 0, 0), (0.50, 0.50, pad_t), COLORS["spot_green"], with_collision=False))

    # L1 Perimeter Barriers (0.08m high, 0.04m thick, open at Transfer Areas Y in [-1.80, -0.80])
    bh = 0.08
    bt = 0.04
    bz = l1_h + bh / 2.0
    static_parts.append(box_visual_collision("l1_barrier_front", (0.0, -3.00 + bt / 2, bz, 0, 0, 0), (6.00, bt, bh), COLORS["gray_struct"]))
    static_parts.append(box_visual_collision("l1_barrier_back", (0.0, 3.00 - bt / 2, bz, 0, 0, 0), (6.00, bt, bh), COLORS["gray_struct"]))
    for side, sx in [("left", -3.00 + bt / 2), ("right", 3.00 - bt / 2)]:
        static_parts.append(box_visual_collision(f"l1_barrier_{side}_front", (sx, -2.40, bz, 0, 0, 0), (bt, 1.20, bh), COLORS["gray_struct"]))
        static_parts.append(box_visual_collision(f"l1_barrier_{side}_back", (sx, 1.10, bz, 0, 0, 0), (bt, 3.80, bh), COLORS["gray_struct"]))

    # L1 Center Divider Fence (X = 0, outside L2 and L1 Shared Areas)
    for idx, (y0, y1) in enumerate([(-2.25, -1.50), (1.50, 2.25)]):
        static_parts.append(box_visual_collision(f"l1_divider_{idx}", (0.0, (y0 + y1) / 2, bz, 0, 0, 0), (bt, y1 - y0, bh), COLORS["pillar_brown"]))

    # 5. Transfer Areas (1000 x 1000 mm, height 600mm, Y in [-1.80, -0.80])
    static_parts.append(box_visual_collision("transfer_red", (-3.50, -1.30, l1_h / 2, 0, 0, 0), (1.00, 1.00, l1_h), COLORS["transfer_red"], mu=1.0))
    static_parts.append(box_visual_collision("transfer_blue", (3.50, -1.30, l1_h / 2, 0, 0, 0), (1.00, 1.00, l1_h), COLORS["transfer_blue"], mu=1.0))

    # 6. L1 Stairs (3 steps x 300mm tread x 150mm rise, Y in [-2.70, -1.80])
    for side, sx, col in [("red", -3.50, COLORS["l1_red"]), ("blue", 3.50, COLORS["l1_blue"])]:
        for step_idx in range(3):
            sh = (step_idx + 1) * 0.15
            sy = -2.55 + step_idx * 0.30
            static_parts.append(box_visual_collision(f"stairs_{side}_{step_idx + 1}", (sx, sy, sh / 2.0, 0, 0, 0), (1.00, 0.30, sh), col, mu=1.0))

    # 7. Level 2 Platform (3000 x 3000 mm, height 300 mm above L1 -> z = 0.60 to 0.90)
    l2_h = 0.30
    l2_top = l1_h + l2_h
    static_parts.append(box_visual_collision("l2_platform", (0.0, 0.0, l1_h + l2_h / 2.0, 0, 0, 0), (3.00, 3.00, l2_h), COLORS["gray_struct"], mu=1.0))
    l2_pz = l2_top + pad_t / 2.0
    for sname, sx, sy in [("spot_l2_nw", -1.25, 1.25), ("spot_l2_ne", 1.25, 1.25), ("spot_l2_sw", -1.25, -1.25), ("spot_l2_se", 1.25, -1.25)]:
        static_parts.append(box_visual_collision(sname, (sx, sy, l2_pz, 0, 0, 0), (0.50, 0.50, pad_t), COLORS["spot_green"], with_collision=False))

    # 8. Dynamic Game Objects
    dynamic_models: list[str] = []

    # 20 Red + 20 Blue Earth Blocks inside Storage Areas (5 cols x 2 rows x 2 stacked high)
    for team, x_start, col in [("red", -5.28, COLORS["zone_red"]), ("blue", 3.72, COLORS["zone_blue"])]:
        idx = 1
        for layer in range(2):
            bz_blk = 0.175 + layer * 0.352
            for row in range(2):
                by_blk = 4.78 + row * 0.44
                for c in range(5):
                    bx_blk = x_start + c * 0.39
                    dynamic_models.append(earth_block_model(f"earth_block_{team}_{idx:02d}", bx_blk, by_blk, bz_blk, col))
                    idx += 1

    # 12 Sky Blocks in 5x5 Ground Shared Area per Figure 4 (yaw rotates Red/Blue faces)
    sky_placements = [
        (0, 1, -math.pi / 2), (0, 3, math.pi / 2),
        (1, 0, 0.0),          (1, 2, math.pi),      (1, 4, 0.0),
        (2, 1, 0.0),                                (2, 3, math.pi),
        (3, 0, math.pi),      (3, 2, 0.0),          (3, 4, math.pi),
        (4, 1, math.pi / 2),  (4, 3, -math.pi / 2),
    ]
    for idx, (r, c, yaw) in enumerate(sky_placements, start=1):
        sx = (c - 2) * 0.20
        sy = gsa_y + (2 - r) * 0.20
        dynamic_models.append(sky_block_model(f"sky_block_{idx:02d}", sx, sy, 0.102, yaw))

    # Mustika seated in Mustika Pillar top rim
    mustika_z = 0.50 + math.sqrt(0.105**2 - 0.090**2) + 0.002
    dynamic_models.append(mustika_model(0.0, mustika_y, mustika_z))

    return f"""<?xml version="1.0" ?>
<!--
  ABU Robocon 2027 ("The Pursuit of Mustika Nusantara") 1:1 Scale Arena
  Generated from ABU Robocon 2027 Official Rulebook V1.1
-->
<sdf version="1.8">
  <world name="robocon_2027_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <scene>
      <ambient>0.65 0.65 0.65 1</ambient>
      <background>0.78 0.85 0.92 1</background>
      <shadows>false</shadows>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 12 0 0 0</pose>
      <diffuse>0.90 0.90 0.90 1</diffuse>
      <specular>0.25 0.25 0.25 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.35 0.25 -0.90</direction>
    </light>

    <model name="robocon_2027_field">
      <static>true</static>
      <link name="field_link">
        {''.join(static_parts)}
      </link>
    </model>

    {ramp_model("ramp_red", -3.50, -0.80, 2.70, 1.00, l1_h, COLORS["ramp_red"])}
    {ramp_model("ramp_blue", 3.50, -0.80, 2.70, 1.00, l1_h, COLORS["ramp_blue"])}

    {pillar_model("mustika_pillar", 0.0, mustika_y, 0.0, 0.50)}
    {pillar_model("central_pillar", 0.0, 0.0, l2_top, 0.80)}

    {''.join(dynamic_models)}
  </world>
</sdf>
"""


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "worlds" / "robocon_2027.sdf"
    out_path.write_text(build_world(), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
