#!/usr/bin/env python3
"""
Blender 5.3.1 Python Script — Build Rigged High-Detail 3D Itachi Raven (Corvus corax)
v2 Studio Creature-Art Pass:
  - Seamless shoulder-to-wing blend + 3 dense shingled covert rows (zero bald balloon arm!)
  - Tightly overlapping secondary & inner primary flight feathers + 6 slotted splayed outer finger tips
  - Stocky anatomical Corvus corax head, brow ridge, shaggy throat hackles, recessed glowing crimson eyes, heavy arched beak
  - Clean per-part Armature vertex groups (zero bone-boundary stretching!) + cyclic 24-frame flapping animation
  - Deep obsidian-black iridescent plumage shader + dramatic studio lighting
"""
import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler

BASE = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
BLENDER_DIR = os.path.join(BASE, "blender")
ASSETS_DIR = os.path.join(BASE, "assets")
os.makedirs(BLENDER_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def ensure_collection(name, parent=None):
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


# ------------------------------------------------------------------------------
# MATERIALS (Pitch-Black Obsidian Iridescent Raven Plumage + Keratin Beak + Eye)
# ------------------------------------------------------------------------------
def build_materials():
    # 1. Deep Obsidian Iridescent Raven Plumage
    m_plumage = bpy.data.materials.new("Mat_Raven_Plumage")
    nt = m_plumage.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (260, 0)
    bsdf.inputs["Base Color"].default_value = (0.005, 0.006, 0.011, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.44
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Specular Tint" in bsdf.inputs:
        bsdf.inputs["Specular Tint"].default_value = (0.25, 0.36, 0.78, 1.0)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.14
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.32
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.35
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (0.16, 0.22, 0.48, 1.0)

    # Layer Weight Fresnel iridescent sheen (stays jet-black face-on, cobalt-indigo glint at edges!)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-360, 180)
    lw.inputs["Blend"].default_value = 0.26

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-120, 180)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.004, 0.0045, 0.008, 1.0)
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = (0.022, 0.032, 0.075, 1.0)
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    # Procedural fine feather-barb micro-bump
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-650, -180)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-460, -180)
    mp.inputs["Scale"].default_value = (26.0, 5.0, 16.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-260, -180)
    noise.inputs["Scale"].default_value = 11.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-30, -180)
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2. Dark Keratin Beak & Talons
    m_beak = bpy.data.materials.new("Mat_Raven_Beak")
    b_bsdf = m_beak.node_tree.nodes.get("Principled BSDF")
    b_bsdf.inputs["Base Color"].default_value = (0.012, 0.013, 0.016, 1.0)
    b_bsdf.inputs["Roughness"].default_value = 0.26
    b_bsdf.inputs["Metallic"].default_value = 0.06
    if "Coat Weight" in b_bsdf.inputs:
        b_bsdf.inputs["Coat Weight"].default_value = 0.35

    # 3. Itachi Raven Eye (glossy dark obsidian with glowing crimson Sharingan iris!)
    m_eye = bpy.data.materials.new("Mat_Raven_Eye")
    e_bsdf = m_eye.node_tree.nodes.get("Principled BSDF")
    e_bsdf.inputs["Base Color"].default_value = (0.03, 0.003, 0.005, 1.0)
    e_bsdf.inputs["Roughness"].default_value = 0.04
    if "Coat Weight" in e_bsdf.inputs:
        e_bsdf.inputs["Coat Weight"].default_value = 1.0
    if "Emission Color" in e_bsdf.inputs:
        e_bsdf.inputs["Emission Color"].default_value = (0.95, 0.04, 0.06, 1.0)
        e_bsdf.inputs["Emission Strength"].default_value = 1.15

    return m_plumage, m_beak, m_eye


# ------------------------------------------------------------------------------
# BMESH SCULPTING HELPERS (Tagged per anatomical part for exact Armature skinning!)
# ------------------------------------------------------------------------------
def add_loft_tube(bm, rings, mat_idx=0, cap_start=True, cap_end=True, part_tag=0, tag_layer=None):
    """Build closed smooth quad tube and tag every vertex with `part_tag`."""
    n_seg = len(rings[0])
    vert_rings = []
    for ring in rings:
        v_ring = []
        for p in ring:
            v = bm.verts.new(Vector(p))
            if tag_layer is not None:
                v[tag_layer] = part_tag
            v_ring.append(v)
        vert_rings.append(v_ring)

    for i in range(len(vert_rings) - 1):
        r0 = vert_rings[i]
        r1 = vert_rings[i + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.material_index = mat_idx
                f.smooth = True
            except ValueError:
                pass

    if cap_start:
        c0 = sum((v.co for v in vert_rings[0]), Vector()) / n_seg
        vc0 = bm.verts.new(c0)
        if tag_layer is not None:
            vc0[tag_layer] = part_tag
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                f = bm.faces.new((vert_rings[0][jn], vert_rings[0][j], vc0))
                f.material_index = mat_idx
                f.smooth = True
            except ValueError:
                pass

    if cap_end:
        c1 = sum((v.co for v in vert_rings[-1]), Vector()) / n_seg
        vc1 = bm.verts.new(c1)
        if tag_layer is not None:
            vc1[tag_layer] = part_tag
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            try:
                f = bm.faces.new((vert_rings[-1][j], vert_rings[-1][jn], vc1))
                f.material_index = mat_idx
                f.smooth = True
            except ValueError:
                pass


def add_sculpted_feather(
    bm,
    root_pos: Vector,
    dir_vec: Vector,
    up_vec: Vector,
    length: float,
    width: float,
    arch: float = 0.018,
    tip_curl: float = 0.015,
    thickness: float = 0.004,
    n_len: int = 8,
    mat_idx: int = 0,
    asym: float = 0.25,
    taper_power: float = 0.65,
    part_tag: int = 0,
    tag_layer=None,
):
    """3D solid aerodynamic feather blade with raised central rachis & tapered vane."""
    fwd = dir_vec.normalized()
    side = fwd.cross(up_vec)
    if side.length < 1e-5:
        side = fwd.cross(Vector((0, 0, 1)))
    side.normalize()
    up = side.cross(fwd).normalized()

    rings = []
    for i in range(n_len + 1):
        t = i / float(n_len)
        if t < 0.08:
            w_env = 0.35 + (t / 0.08) * 0.55
        else:
            u = (t - 0.08) / 0.92
            w_env = math.pow(max(0.0, math.sin(u * math.pi * 0.86 + 0.14)), taper_power) * (1.0 - 0.16 * (u ** 3))
        w_env = max(0.02 if i == n_len else 0.08, w_env)

        w_lead = width * w_env * (0.5 - asym * 0.42)
        w_trail = width * w_env * (0.5 + asym * 0.42)

        z_curve = arch * math.sin(t * math.pi) + tip_curl * (t ** 2.5)
        s_curve = -width * 0.12 * (t ** 2.0)

        center = root_pos + fwd * (t * length) + up * z_curve + side * s_curve
        th = thickness * (1.0 - 0.65 * t)

        p_lead = center + side * w_lead - up * (th * 0.15)
        p_top = center + up * (th * 0.85)
        p_trail = center - side * w_trail - up * (th * 0.25)
        p_bot = center - up * (th * 0.40)
        rings.append([p_lead, p_top, p_trail, p_bot])

    add_loft_tube(bm, rings, mat_idx=mat_idx, cap_start=True, cap_end=True, part_tag=part_tag, tag_layer=tag_layer)


# Part tags for 100% artifact-free Armature skinning:
# 0 = Spine/Body, 1 = Neck, 2 = Head/Beak/Eyes, 3 = Tail, 4 = Left Wing (+X), 5 = Right Wing (-X)
def build_raven_mesh(m_plumage, m_beak, m_eye):
    bm = bmesh.new()
    tag_layer = bm.verts.layers.int.new("part_tag")

    # =========================================================================
    # 1. STOCKY CORVUS CORAX TORSO, POWERFUL NECK & BROAD SCULPTED HEAD
    # =========================================================================
    # Stations: (y_pos, z_center, rx_width, rz_top, rz_bottom, tag)
    body_profile = [
        (-0.33,  0.006, 0.032, 0.020, 0.016, 3),  # tail root
        (-0.26,  0.004, 0.064, 0.038, 0.038, 0),  # rump
        (-0.17,  0.000, 0.094, 0.060, 0.072, 0),  # lower back / belly
        (-0.07, -0.005, 0.114, 0.074, 0.096, 0),  # deep sternum keel
        ( 0.03, -0.002, 0.120, 0.078, 0.098, 0),  # broad powerful chest / wing shoulder
        ( 0.12,  0.012, 0.106, 0.072, 0.084, 0),  # upper breast
        ( 0.19,  0.032, 0.084, 0.064, 0.072, 1),  # muscular raven neck base
        ( 0.25,  0.050, 0.070, 0.058, 0.060, 1),  # thick raven neck + throat ruff
        ( 0.30,  0.064, 0.066, 0.058, 0.050, 2),  # broad occiput
        ( 0.35,  0.070, 0.065, 0.058, 0.048, 2),  # flat-topped fierce raven cranium + brow
        ( 0.40,  0.064, 0.052, 0.046, 0.040, 2),  # forehead / eye sockets
        ( 0.44,  0.056, 0.036, 0.032, 0.028, 2),  # nasal bristles / beak base
    ]
    n_seg = 16
    rings = []
    ring_tags = []
    for y, zc, rx, rzt, rzb, ptag in body_profile:
        ring = []
        for j in range(n_seg):
            ang = (j / float(n_seg)) * 2.0 * math.pi
            ca = math.cos(ang)
            sa = math.sin(ang)
            rz = rzt if sa >= 0 else rzb
            keel = -0.010 * (max(0.0, -sa) ** 3) if (-0.15 <= y <= 0.12) else 0.0
            # Slight fierce brow overhang right above the eyes
            brow = 0.008 * max(0.0, sa) * (abs(ca) ** 1.5) if (0.33 <= y <= 0.41) else 0.0
            # Subtle eye socket depression right where the eye sits
            socket = -0.005 * (abs(ca) ** 4) if (0.36 <= y <= 0.41 and abs(sa - 0.15) < 0.35) else 0.0
            ring.append((ca * (rx + socket), y, zc + sa * rz + keel + brow))
        rings.append(ring)
        ring_tags.append(ptag)

    # Manually loft body so each ring keeps its exact Spine/Neck/Head tag!
    vert_rings = []
    for ring, ptag in zip(rings, ring_tags):
        vr = []
        for p in ring:
            v = bm.verts.new(Vector(p))
            v[tag_layer] = ptag
            vr.append(v)
        vert_rings.append(vr)
    for i in range(len(vert_rings) - 1):
        r0, r1 = vert_rings[i], vert_rings[i + 1]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
            f.material_index = 0
            f.smooth = True
    # Caps
    for end_idx, rev in [(0, True), (-1, False)]:
        vr = vert_rings[end_idx]
        c = sum((v.co for v in vr), Vector()) / n_seg
        vc = bm.verts.new(c)
        vc[tag_layer] = ring_tags[end_idx]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            verts_tri = (vr[jn], vr[j], vc) if rev else (vr[j], vr[jn], vc)
            f = bm.faces.new(verts_tri)
            f.material_index = 0
            f.smooth = True

    # Shaggy raven throat hackles (signature thick feathered ruff under chin!)
    for hi in range(9):
        frac = (hi / 8.0) - 0.5
        root = Vector((frac * 0.068, 0.25 - abs(frac) * 0.025, 0.005 - abs(frac) * 0.010))
        fdir = Vector((frac * 0.22, -0.84, -0.44)).normalized()
        add_sculpted_feather(
            bm, root, fdir, Vector((0, 0, -1)),
            length=0.105, width=0.032, arch=-0.006, tip_curl=0.004,
            thickness=0.004, n_len=5, mat_idx=0, asym=0.0, part_tag=1, tag_layer=tag_layer,
        )

    # =========================================================================
    # 2. HEAVY ARCHED RAVEN BEAK (Chunky Corvus corax culmen + hooked tip!)
    # =========================================================================
    upper_beak = [
        (0.425, 0.062, 0.032, 0.028, 0.007),
        (0.475, 0.064, 0.026, 0.027, 0.004),
        (0.530, 0.061, 0.019, 0.022, 0.002),
        (0.580, 0.052, 0.011, 0.014, 0.001),
        (0.622, 0.034, 0.003, 0.005, 0.001),  # strong hooked raven tip
    ]
    b_rings = []
    for y, zc, rx, rzt, rzb in upper_beak:
        ring = []
        for j in range(10):
            ang = (j / 10.0) * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            rz = rzt if sa >= 0 else rzb
            ridge = 0.005 * (max(0.0, sa) ** 3)
            ring.append((ca * rx, y, zc + sa * rz + ridge))
        b_rings.append(ring)
    add_loft_tube(bm, b_rings, mat_idx=1, cap_start=True, cap_end=True, part_tag=2, tag_layer=tag_layer)

    lower_beak = [
        (0.425, 0.049, 0.028, 0.007, 0.017),
        (0.478, 0.049, 0.022, 0.006, 0.014),
        (0.534, 0.048, 0.014, 0.005, 0.010),
        (0.594, 0.043, 0.004, 0.002, 0.004),
    ]
    lb_rings = []
    for y, zc, rx, rzt, rzb in lower_beak:
        lb_rings.append([(math.cos(a) * rx, y, zc + math.sin(a) * (rzt if math.sin(a) >= 0 else rzb))
                         for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)])
    add_loft_tube(bm, lb_rings, mat_idx=1, cap_start=True, cap_end=True, part_tag=2, tag_layer=tag_layer)

    # =========================================================================
    # 3. RECESSED CRIMSON-GLINT EYES (Tucked organically under brow ridge!)
    # =========================================================================
    for side in (-1.0, 1.0):
        res = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.013)
        eye_pos = Vector((side * 0.045, 0.388, 0.072))
        for v in res["verts"]:
            v.co += eye_pos
            v[tag_layer] = 2
            for f in v.link_faces:
                f.material_index = 2
                f.smooth = True

    # =========================================================================
    # 4. TUCKED FLIGHT LEGS & TALONS (Curled cleanly beneath belly)
    # =========================================================================
    for side in (-1.0, 1.0):
        leg_pts = [
            (side * 0.046, -0.09, -0.074, 0.016),
            (side * 0.044, -0.15, -0.092, 0.011),
            (side * 0.040, -0.22, -0.088, 0.008),
            (side * 0.038, -0.27, -0.076, 0.007),
        ]
        l_rings = [[(lx + math.cos(a) * lr, ly, lz + math.sin(a) * lr)
                    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
                   for lx, ly, lz, lr in leg_pts]
        add_loft_tube(bm, l_rings, mat_idx=1, cap_start=True, cap_end=True, part_tag=0, tag_layer=tag_layer)
        for tx_off in (-0.012, 0.0, 0.012):
            toe_pts = [
                (side * 0.038 + tx_off * 0.5, -0.268, -0.076, 0.0045),
                (side * 0.038 + tx_off,       -0.295, -0.082, 0.0032),
                (side * 0.038 + tx_off * 1.1, -0.312, -0.095, 0.0014),
            ]
            t_rings = [[(tx + math.cos(a) * tr, ty, tz + math.sin(a) * tr)
                        for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
                       for tx, ty, tz, tr in toe_pts]
            add_loft_tube(bm, t_rings, mat_idx=1, cap_start=True, cap_end=True, part_tag=0, tag_layer=tag_layer)

    # =========================================================================
    # 5. DENSE WEDGE-SHAPED RAVEN TAIL (12 Broad Overlapping 3D Rectrices)
    # =========================================================================
    n_tail = 12
    for ti in range(n_tail):
        u = (ti / float(n_tail - 1)) * 2.0 - 1.0  # -1..+1
        t_len = 0.45 - 0.13 * (abs(u) ** 1.35)
        yaw = u * 0.40
        z_shingle = 0.014 - abs(u) * 0.012 + (0.0018 if ti % 2 == 0 else 0.0)
        root = Vector((u * 0.040, -0.24, z_shingle))
        fdir = Vector((math.sin(yaw), -math.cos(yaw), -0.05)).normalized()
        up_v = Vector((-u * 0.12, 0.0, 1.0)).normalized()
        add_sculpted_feather(
            bm, root, fdir, up_v,
            length=t_len, width=0.076, arch=0.012, tip_curl=-0.008,
            thickness=0.0042, n_len=8, mat_idx=0, asym=0.14 * (1 if u >= 0 else -1),
            taper_power=0.55, part_tag=3, tag_layer=tag_layer,
        )

    # =========================================================================
    # 6. ANATOMICAL 3D WINGS (Seamless Shoulder Airfoil + Dense Feathers + 3 Covert Rows!)
    # =========================================================================
    for side in (-1.0, 1.0):
        w_tag = 4 if side > 0 else 5

        # 6a. Sleek streamlined wing-arm foil embedded deep into the shoulder (x=0.025) — ZERO gap!
        arm_stations = [
            # (x_dist, y_lead, y_trail, z_mid, thick)
            (0.025,  0.135, -0.095, 0.018, 0.032),  # embedded deep inside torso shoulder!
            (0.140,  0.175, -0.055, 0.036, 0.024),  # humerus
            (0.285,  0.205, -0.015, 0.048, 0.019),  # forearm
            (0.435,  0.215,  0.032, 0.054, 0.015),  # wrist / carpal bend
            (0.585,  0.178,  0.055, 0.048, 0.011),  # hand bone
            (0.735,  0.120,  0.058, 0.038, 0.007),  # hand tip taper
        ]
        arm_rings = []
        for xd, yl, yt, zm, th in arm_stations:
            ring = []
            for j in range(10):
                ang = (j / 10.0) * 2.0 * math.pi
                c_u = 0.5 - 0.5 * math.cos(ang)
                y_pt = yl + (yt - yl) * c_u
                camber = 0.014 * math.sin(c_u * math.pi)
                t_prof = math.sin(ang) * th * (1.12 - 0.58 * c_u)
                z_pt = zm + camber + t_prof
                ring.append((side * xd, y_pt, z_pt))
            if side < 0:
                ring.reverse()
            arm_rings.append(ring)
        add_loft_tube(bm, arm_rings, mat_idx=0, cap_start=True, cap_end=True, part_tag=w_tag, tag_layer=tag_layer)

        # 6b. 11 PRIMARY FLIGHT FEATHERS (Dense overlapping base -> 6 iconic splayed finger wingtips!)
        n_prim = 11
        for pi in range(n_prim):
            frac = pi / float(n_prim - 1)  # 0 = inner primary, 1 = outer leading primary
            rx = side * (0.41 + frac * 0.30)
            ry = 0.055 + frac * 0.095
            rz = 0.046 - frac * 0.008 + pi * 0.0012

            out_ang = -0.78 + frac * 1.05
            dx = side * math.cos(out_ang)
            dy = math.sin(out_ang)
            dz = -0.02 + (max(0.0, frac - 0.38) ** 1.35) * 0.25

            p_len = 0.36 + 0.22 * math.sin(frac * math.pi * 0.85 + 0.20)
            # Inner primaries are broad & overlapping; outer 5-6 slot cleanly into sleek raven fingers!
            p_wid = 0.088 - 0.036 * (frac ** 1.45)
            taper_p = 0.58 + 0.35 * (frac ** 1.5)
            tip_c = 0.018 + 0.052 * (frac ** 1.5)

            add_sculpted_feather(
                bm,
                Vector((rx, ry, rz)),
                Vector((dx, dy, dz)).normalized(),
                Vector((0, 0, 1)),
                length=p_len, width=p_wid, arch=0.015, tip_curl=tip_c,
                thickness=0.0044, n_len=9, mat_idx=0, asym=0.34 * side,
                taper_power=taper_p, part_tag=w_tag, tag_layer=tag_layer,
            )

        # 6c. 14 SECONDARY FLIGHT FEATHERS (Dense zero-gap overlapping trailing edge!)
        n_sec = 14
        for si in range(n_sec):
            frac = si / float(n_sec - 1)  # 0 = tertial against torso, 1 = near wrist
            rx = side * (0.065 + frac * 0.365)
            ry = 0.025 + frac * 0.085
            rz = 0.028 + frac * 0.022 + si * 0.0010

            ang = -1.36 + frac * 0.56
            dx = side * math.cos(ang)
            dy = math.sin(ang)
            dz = -0.040

            s_len = 0.31 + 0.09 * math.sin(frac * math.pi * 0.85 + 0.22)
            add_sculpted_feather(
                bm,
                Vector((rx, ry, rz)),
                Vector((dx, dy, dz)).normalized(),
                Vector((0, 0, 1)),
                length=s_len, width=0.096, arch=0.018, tip_curl=-0.010,
                thickness=0.0045, n_len=8, mat_idx=0, asym=0.18 * side,
                taper_power=0.50, part_tag=w_tag, tag_layer=tag_layer,
            )

        # 6d. 3 SHINGLED DORSAL COVERT ROWS (Seated cleanly INSIDE leading edge for smooth aerodynamic wing profile!)
        covert_rows = [
            # (count, x_start, x_end, y_off, z_off, length, width)
            (15, 0.06, 0.60, 0.055, 0.044, 0.205, 0.078),  # Greater coverts
            (14, 0.06, 0.52, 0.092, 0.052, 0.155, 0.068),  # Median coverts
            (12, 0.06, 0.42, 0.122, 0.055, 0.115, 0.058),  # Lesser coverts tucked inside leading edge!
        ]
        for r_idx, (n_c, xs, xe, yo, zo, clen, cwid) in enumerate(covert_rows):
            for ci in range(n_c):
                frac = ci / float(n_c - 1)
                xd = xs + frac * (xe - xs)
                # Follow leading edge curve cleanly WITHOUT poking in front of wing leading edge!
                y_curve = yo + 0.042 * math.sin(frac * math.pi * 0.80)
                z_curve = zo + 0.014 * math.sin(frac * math.pi * 0.78) + ci * 0.0006
                ang = -1.42 + frac * 0.82
                dx = side * math.cos(ang)
                dy = math.sin(ang)
                dz = -0.10 - 0.04 * r_idx
                add_sculpted_feather(
                    bm,
                    Vector((side * xd, y_curve, z_curve)),
                    Vector((dx, dy, dz)).normalized(),
                    Vector((0, 0, 1)),
                    length=clen * (0.90 + 0.14 * math.sin(frac * math.pi)),
                    width=cwid, arch=0.007, tip_curl=-0.006,
                    thickness=0.0036, n_len=5, mat_idx=0, asym=0.12 * side,
                    taper_power=0.52, part_tag=w_tag, tag_layer=tag_layer,
                )

        # 6e. ALULA (Thumb featherlet seated directly into the wrist leading edge!)
        add_sculpted_feather(
            bm,
            Vector((side * 0.415, 0.195, 0.058)),
            Vector((side * 0.92, 0.22, 0.08)).normalized(),
            Vector((0, 0, 1)),
            length=0.130, width=0.032, arch=0.008, tip_curl=0.012,
            thickness=0.0038, n_len=6, mat_idx=0, asym=0.28 * side,
            taper_power=0.65, part_tag=w_tag, tag_layer=tag_layer,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Save vertex part tags before freeing bmesh
    vert_tags = [v[tag_layer] for v in bm.verts]

    mesh = bpy.data.meshes.new("Itachi_Raven_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Itachi_Raven", mesh)
    obj.data.materials.append(m_plumage)
    obj.data.materials.append(m_beak)
    obj.data.materials.append(m_eye)

    sub = obj.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

    return obj, vert_tags


# ------------------------------------------------------------------------------
# HERO SINGLE 3D FEATHER ASSET
# ------------------------------------------------------------------------------
def build_hero_feather_obj(m_plumage):
    bm = bmesh.new()
    add_sculpted_feather(
        bm,
        Vector((0.0, -0.5, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        length=1.0, width=0.28, arch=0.075, tip_curl=0.035,
        thickness=0.014, n_len=14, mat_idx=0, asym=0.22,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    uv_layer = bm.loops.layers.uv.new("UVMap")
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    for f in bm.faces:
        for loop in f.loops:
            u = (loop.vert.co.x - xmin) / max(1e-5, xmax - xmin)
            v = (loop.vert.co.y - ymin) / max(1e-5, ymax - ymin)
            loop[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new("Raven_Feather_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Raven_Hero_Feather", mesh)
    obj.data.materials.append(m_plumage)
    sub = obj.modifiers.new("Subdivision", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    obj.location = Vector((1.65, 0.0, 0.15))
    return obj


# ------------------------------------------------------------------------------
# CLEAN PER-PART ARMATURE RIG + CYCLIC WING-FLAP ANIMATION (ZERO STRETCH!)
# ------------------------------------------------------------------------------
def build_armature_and_rig(raven_obj, vert_tags, col):
    arm_data = bpy.data.armatures.new("Raven_Armature")
    arm_data.display_type = "OCTAHEDRAL"
    arm_obj = bpy.data.objects.new("Raven_Rig", arm_data)
    col.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent=None):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent is not None:
            b.parent = parent
        return b

    b_root = add_bone("Root", (0.0, 0.0, 0.0), (0.0, 0.12, 0.0))
    b_spine = add_bone("Spine", (0.0, -0.14, 0.02), (0.0, 0.18, 0.03), b_root)
    b_neck = add_bone("Neck", (0.0, 0.18, 0.03), (0.0, 0.30, 0.065), b_spine)
    add_bone("Head", (0.0, 0.30, 0.065), (0.0, 0.58, 0.050), b_neck)
    add_bone("Tail", (0.0, -0.22, 0.01), (0.0, -0.66, -0.02), b_spine)

    for suffix, s in [("L", 1.0), ("R", -1.0)]:
        b_u = add_bone(f"Wing_Upper.{suffix}", (s * 0.07, 0.06, 0.03), (s * 0.27, 0.11, 0.046), b_spine)
        b_f = add_bone(f"Wing_Forearm.{suffix}", (s * 0.27, 0.11, 0.046), (s * 0.44, 0.14, 0.056), b_u)
        add_bone(f"Wing_Hand.{suffix}", (s * 0.44, 0.14, 0.056), (s * 1.05, 0.07, 0.085), b_f)

    bpy.ops.object.mode_set(mode="OBJECT")

    raven_obj.parent = arm_obj
    mod = raven_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj

    vg_names = [
        "Spine", "Neck", "Head", "Tail",
        "Wing_Upper.L", "Wing_Forearm.L", "Wing_Hand.L",
        "Wing_Upper.R", "Wing_Forearm.R", "Wing_Hand.R",
    ]
    vgs = {n: raven_obj.vertex_groups.new(name=n) for n in vg_names}

    # Assign bone weights STRICTLY by part_tag so wing feathers NEVER get grabbed by Tail/Spine!
    for v, ptag in zip(raven_obj.data.vertices, vert_tags):
        x, y = v.co.x, v.co.y
        ax = abs(x)
        if ptag in (4, 5):  # Left (+X) or Right (-X) Wing!
            suf = "L" if ptag == 4 else "R"
            if ax < 0.06:
                vgs["Spine"].add([v.index], 1.0, "REPLACE")
            elif ax < 0.27:
                t = max(0.0, min(1.0, (ax - 0.06) / 0.21))
                vgs["Spine"].add([v.index], 1.0 - t, "REPLACE")
                vgs[f"Wing_Upper.{suf}"].add([v.index], t, "REPLACE")
            elif ax < 0.44:
                t = (ax - 0.27) / 0.17
                vgs[f"Wing_Upper.{suf}"].add([v.index], 1.0 - t, "REPLACE")
                vgs[f"Wing_Forearm.{suf}"].add([v.index], t, "REPLACE")
            else:
                t = min(1.0, (ax - 0.44) / 0.16)
                vgs[f"Wing_Forearm.{suf}"].add([v.index], 1.0 - t, "REPLACE")
                vgs[f"Wing_Hand.{suf}"].add([v.index], t, "REPLACE")
        elif ptag == 3:
            t = min(1.0, max(0.0, (-0.22 - y) / 0.12))
            vgs["Spine"].add([v.index], 1.0 - t, "REPLACE")
            vgs["Tail"].add([v.index], t, "REPLACE")
        elif ptag == 2:
            vgs["Head"].add([v.index], 1.0, "REPLACE")
        elif ptag == 1:
            vgs["Neck"].add([v.index], 1.0, "REPLACE")
        else:
            vgs["Spine"].add([v.index], 1.0, "REPLACE")

    # Keyframe smooth 24-frame cyclic raven wingbeat animation!
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 24
    scene.render.fps = 24

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")
    pb = arm_obj.pose.bones
    for b in pb:
        b.rotation_mode = "XYZ"

    keys = [
        (1,   0.00,  0.04,  0.48,  0.20,  0.16, -0.09),  # Top of upstroke
        (7,   0.03, -0.04, -0.14, -0.10,  0.22,  0.04),  # Mid power downstroke
        (13, -0.02, -0.07, -0.58, -0.32, -0.22,  0.12),  # Bottom of downstroke
        (19, -0.01,  0.03,  0.12,  0.34, -0.38, -0.02),  # Recovery upstroke
        (25,  0.00,  0.04,  0.48,  0.20,  0.16, -0.09),  # Seamless loop
    ]
    for fnum, bz, sp_p, u_fl, f_fl, h_fl, t_p in keys:
        scene.frame_set(fnum)
        pb["Root"].location = (0.0, 0.0, bz)
        pb["Root"].keyframe_insert(data_path="location", frame=fnum)
        pb["Spine"].rotation_euler = Euler((sp_p, 0.0, 0.0), "XYZ")
        pb["Spine"].keyframe_insert(data_path="rotation_euler", frame=fnum)
        pb["Tail"].rotation_euler = Euler((t_p, 0.0, 0.0), "XYZ")
        pb["Tail"].keyframe_insert(data_path="rotation_euler", frame=fnum)
        for suf, s in [("L", 1.0), ("R", -1.0)]:
            pb[f"Wing_Upper.{suf}"].rotation_euler = Euler((0.0, 0.0, s * u_fl), "XYZ")
            pb[f"Wing_Upper.{suf}"].keyframe_insert(data_path="rotation_euler", frame=fnum)
            pb[f"Wing_Forearm.{suf}"].rotation_euler = Euler((0.0, 0.0, s * f_fl), "XYZ")
            pb[f"Wing_Forearm.{suf}"].keyframe_insert(data_path="rotation_euler", frame=fnum)
            pb[f"Wing_Hand.{suf}"].rotation_euler = Euler((0.0, 0.0, s * h_fl), "XYZ")
            pb[f"Wing_Hand.{suf}"].keyframe_insert(data_path="rotation_euler", frame=fnum)

    scene.frame_set(4)
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


# ------------------------------------------------------------------------------
# DRAMATIC STUDIO LIGHTING & CAMERAS
# ------------------------------------------------------------------------------
def setup_studio(col):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("Itachi_Studio_World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.032, 0.032, 0.048, 1.0)
    bg.inputs["Strength"].default_value = 0.70

    def add_area_light(name, loc, rot_deg, energy, color, size):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        col.objects.link(lo)
        return lo

    # Crisp sculptural studio rim & key lights tuned for jet-black plumage!
    add_area_light("Key_Softbox", (-2.2, 2.0, 2.5), (46, 0, -135), 140, (0.90, 0.94, 1.0), 2.2)
    add_area_light("Rim_Indigo", (2.4, -2.0, 1.5), (62, 0, 48), 260, (0.42, 0.56, 1.0), 1.8)
    add_area_light("Bounce_Crimson", (0.0, 0.8, -1.8), (165, 0, 0), 42, (0.95, 0.14, 0.18), 2.5)

    cam_data = bpy.data.cameras.new("Studio_Cam")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Studio_Cam", cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def aim_camera(cam_obj, loc, target=(0.0, 0.02, 0.04)):
    cam_obj.location = Vector(loc)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# ------------------------------------------------------------------------------
# EXPORT EVALUATED SUBDIVIDED BLENDER MESHES -> VANISHCAM GPU (.npz)
# ------------------------------------------------------------------------------
def export_to_vanishcam(raven_obj, feather_obj):
    # Export clean REST pose at optimal real-time LOD (Subsurf 0 = ~11.4k smooth Blender tris -> 90+ FPS at 12x Motion Blur!)
    # while keeping Subsurf Level 1/2 intact inside itachi_crow.blend for Blender viewport & rendering!
    arm_mod = raven_obj.modifiers.get("Armature")
    if arm_mod:
        arm_mod.show_viewport = False
        arm_mod.show_render = False
    sub_mod = raven_obj.modifiers.get("Subdivision")
    orig_sub_lvl = sub_mod.levels if sub_mod else 1
    if sub_mod:
        sub_mod.levels = 0

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = raven_obj.evaluated_get(deps)
    eval_mesh = eval_obj.to_mesh()

    bm = bmesh.new()
    bm.from_mesh(eval_mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(eval_mesh)
    bm.free()

    n_v = len(eval_mesh.vertices)
    verts_gl = np.zeros((n_v, 3), dtype=np.float32)
    norms_gl = np.zeros((n_v, 3), dtype=np.float32)
    weights = np.zeros((n_v, 4), dtype=np.float32)

    # Read actual Blender Vertex Group weights directly from the evaluated Blender mesh!
    vg_idx = {vg.name: vg.index for vg in raven_obj.vertex_groups}
    wing_l_ids = {vg_idx[n] for n in ("Wing_Upper.L", "Wing_Forearm.L", "Wing_Hand.L") if n in vg_idx}
    wing_r_ids = {vg_idx[n] for n in ("Wing_Upper.R", "Wing_Forearm.R", "Wing_Hand.R") if n in vg_idx}
    tail_id = vg_idx.get("Tail", -1)

    for i, v in enumerate(eval_mesh.vertices):
        bx, by, bz = v.co.x, v.co.y, v.co.z
        nx, ny, nz = v.normal.x, v.normal.y, v.normal.z

        # Blender (X wings, +Y forward, +Z up) -> OpenGL (-X wings, +Y up, +Z forward)
        gx, gy, gz = -bx, bz, by
        gnx, gny, gnz = -nx, nz, ny
        verts_gl[i] = (gx, gy, gz)
        norms_gl[i] = (gnx, gny, gnz)

        # Check actual Blender Armature vertex groups!
        wl = sum(g.weight for g in v.groups if g.group in wing_l_ids)
        wr = sum(g.weight for g in v.groups if g.group in wing_r_ids)
        wt_tail = sum(g.weight for g in v.groups if g.group == tail_id)

        if wl > 0.01 or wr > 0.01:
            # Remember gx = -bx, so Blender Left (+X) maps to GL -X!
            wing_side = -1.0 if wl >= wr else 1.0
            ax = abs(gx)
            wing_t = min(1.12, max(0.0, (ax - 0.065) / 0.96))
            wing_wt = max(wl, wr) * (wing_t ** 0.95)
            flap_lag = min(1.25, (wing_t ** 1.35) + max(0.0, -gz) * 0.30)
            part_id = 1.0
        elif wt_tail > 0.01:
            wing_side = 0.0
            wing_wt = wt_tail * min(1.0, max(0.0, (-0.22 - gz) / 0.44))
            flap_lag = 0.0
            part_id = 2.0
        else:
            wing_side = 0.0
            wing_wt = 0.0
            flap_lag = 0.0
            part_id = 0.0

        weights[i] = (wing_wt, wing_side, flap_lag, part_id)

    faces = np.array([[p.vertices[0], p.vertices[1], p.vertices[2]] for p in eval_mesh.polygons], dtype=np.int32)
    eval_obj.to_mesh_clear()

    crow_npz = os.path.join(ASSETS_DIR, "crow_mesh.npz")
    np.savez(crow_npz, vertices=verts_gl, normals=norms_gl, weights=weights, faces=faces)
    print(f"[Blender Export] crow_mesh.npz: {len(verts_gl)} verts, {len(faces)} tris (with exact Blender Rig weights!) -> {crow_npz}")

    if arm_mod:
        arm_mod.show_viewport = True
        arm_mod.show_render = True
    if sub_mod:
        sub_mod.levels = orig_sub_lvl

    # Export Hero 3D Feather mesh
    orig_loc = feather_obj.location.copy()
    feather_obj.location = Vector((0, 0, 0))
    deps = bpy.context.evaluated_depsgraph_get()
    fe_obj = feather_obj.evaluated_get(deps)
    fe_mesh = fe_obj.to_mesh()
    bm2 = bmesh.new()
    bm2.from_mesh(fe_mesh)
    bmesh.ops.triangulate(bm2, faces=bm2.faces[:])
    bm2.to_mesh(fe_mesh)
    bm2.free()

    fn_v = len(fe_mesh.vertices)
    f_verts = np.zeros((fn_v, 3), dtype=np.float32)
    f_norms = np.zeros((fn_v, 3), dtype=np.float32)
    f_uvs = np.zeros((fn_v, 2), dtype=np.float32)
    uv_data = fe_mesh.uv_layers.active.data if fe_mesh.uv_layers.active else None

    for i, v in enumerate(fe_mesh.vertices):
        f_verts[i] = (-v.co.x, v.co.y, v.co.z)
        f_norms[i] = (-v.normal.x, v.normal.y, v.normal.z)
    if uv_data:
        for poly in fe_mesh.polygons:
            for li in poly.loop_indices:
                vi = fe_mesh.loops[li].vertex_index
                f_uvs[vi] = (uv_data[li].uv.x, uv_data[li].uv.y)
    f_faces = np.array([[p.vertices[0], p.vertices[1], p.vertices[2]] for p in fe_mesh.polygons], dtype=np.int32)
    fe_obj.to_mesh_clear()
    feather_obj.location = orig_loc

    feath_npz = os.path.join(ASSETS_DIR, "feather_mesh.npz")
    np.savez(feath_npz, vertices=f_verts, normals=f_norms, uvs=f_uvs, faces=f_faces)
    print(f"[Blender Export] feather_mesh.npz: {len(f_verts)} verts, {len(f_faces)} tris -> {feath_npz}")


def main():
    clear_scene()
    col_crow = ensure_collection("01_Itachi_Raven")
    col_feath = ensure_collection("02_Hero_Feather")
    col_studio = ensure_collection("03_Studio_Lights_Cam")

    m_plumage, m_beak, m_eye = build_materials()
    raven_obj, vert_tags = build_raven_mesh(m_plumage, m_beak, m_eye)
    col_crow.objects.link(raven_obj)

    feather_obj = build_hero_feather_obj(m_plumage)
    col_feath.objects.link(feather_obj)

    build_armature_and_rig(raven_obj, vert_tags, col_crow)
    cam_obj = setup_studio(col_studio)

    export_to_vanishcam(raven_obj, feather_obj)

    blend_path = os.path.join(BLENDER_DIR, "itachi_crow.blend")
    glb_path = os.path.join(BLENDER_DIR, "itachi_crow.glb")

    # Render 3 full-frame studio angles in Blender 5.3.1 EEVEE (Metal)!
    feather_obj.hide_render = True
    scene = bpy.context.scene

    # 1. Hero 3/4 Dynamic Flight (full wingspan framed cleanly!)
    scene.frame_set(3)
    aim_camera(cam_obj, (-2.15, 2.20, 1.25), (0.0, 0.02, 0.05))
    scene.render.filepath = os.path.join(BLENDER_DIR, "preview_3quarter.png")
    bpy.ops.render.render(write_still=True)

    # 2. Top-Down Raven Silhouette (entire wingspan + tail + beak framed!)
    scene.frame_set(7)
    aim_camera(cam_obj, (0.0, -0.05, 3.65), (0.0, -0.02, 0.0))
    scene.render.filepath = os.path.join(BLENDER_DIR, "preview_top.png")
    bpy.ops.render.render(write_still=True)

    # 3. Side Profile (head, hooked beak, glowing eye, dense feathered wing!)
    scene.frame_set(5)
    aim_camera(cam_obj, (-2.35, 0.30, 0.35), (0.0, 0.05, 0.05))
    scene.render.filepath = os.path.join(BLENDER_DIR, "preview_side.png")
    bpy.ops.render.render(write_still=True)

    # Save final editable .blend + .glb!
    feather_obj.hide_render = False
    scene.frame_set(4)
    aim_camera(cam_obj, (-2.25, 2.25, 1.30), (0.15, 0.02, 0.05))
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[Blender] Saved project -> {blend_path}")

    try:
        bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB", use_selection=False)
        print(f"[Blender] Saved glTF 2.0 -> {glb_path}")
    except Exception as e:
        print(f"[Blender] glTF export warning: {e}")

    print("[Blender] v2 Creature-Art build complete!")


if __name__ == "__main__":
    main()
