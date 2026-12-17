#!/usr/bin/env python3
"""
Blender 5.3.1 Asset Generator for VanishCam v5.0 (Thor God of Thunder + Sukuna Space Slice):
  1. Sculpts `BifrostRune` — intricate 3D Norse geometric Bifrost / Yggdrasil rune disc -> assets/bifrost_rune_mesh.npz
  2. Sculpts `SlashArc`    — razor-sharp 3D tapered crescent katana shockwave blade -> assets/slash_arc_mesh.npz
  3. Saves editable Blender 5.3.1 project -> blender/vfx_pack_v5.blend
"""
import math
import os
import bpy
import bmesh
from mathutils import Vector
import numpy as np

BASE = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
ASSETS = os.path.join(BASE, "assets")
BLENDER_DIR = os.path.join(BASE, "blender")
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(BLENDER_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export_mesh_npz(obj, out_path: str, extra_attr_fn=None):
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    me = eval_obj.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.calc_loop_triangles()

    verts = np.array([list(v.co) for v in me.vertices], dtype=np.float32)
    norms = np.array([list(v.normal) for v in me.vertices], dtype=np.float32)
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(n_len > 1e-6, norms / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    faces = np.array([[lt.vertices[0], lt.vertices[1], lt.vertices[2]] for lt in me.loop_triangles], dtype=np.int32)

    data = {"vertices": verts, "normals": norms, "faces": faces}
    if extra_attr_fn is not None:
        data.update(extra_attr_fn(verts, norms))
    np.savez_compressed(out_path, **data)
    eval_obj.to_mesh_clear()
    print(f"[BlenderV5] Exported {obj.name}: {len(verts)} verts, {len(faces)} tris -> {out_path}")


def add_ring(bm, r0, r1, z0, segs=64, thick=0.012):
    it, ot, ib, ob = [], [], [], []
    for i in range(segs):
        a = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(a), math.sin(a)
        it.append(bm.verts.new((ca * r0, sa * r0, z0 + thick * 0.5)))
        ot.append(bm.verts.new((ca * r1, sa * r1, z0 + thick * 0.5)))
        ib.append(bm.verts.new((ca * r0, sa * r0, z0 - thick * 0.5)))
        ob.append(bm.verts.new((ca * r1, sa * r1, z0 - thick * 0.5)))
    for i in range(segs):
        ni = (i + 1) % segs
        bm.faces.new((it[i], ot[i], ot[ni], it[ni]))
        bm.faces.new((ob[i], ib[i], ib[ni], ob[ni]))
        bm.faces.new((ot[i], ob[i], ob[ni], ot[ni]))
        bm.faces.new((ib[i], it[i], it[ni], ib[ni]))


def add_bar(bm, p0, p1, hw, z0=0.0, thick=0.012):
    v0, v1 = Vector(p0), Vector(p1)
    d = v1 - v0
    if d.length < 1e-5:
        return
    perp = Vector((-d.y, d.x)).normalized() * hw
    pts = [v0 - perp, v0 + perp, v1 + perp, v1 - perp]
    top = [bm.verts.new((p.x, p.y, z0 + thick * 0.5)) for p in pts]
    bot = [bm.verts.new((p.x, p.y, z0 - thick * 0.5)) for p in pts]
    bm.faces.new((top[0], top[1], top[2], top[3]))
    bm.faces.new((bot[3], bot[2], bot[1], bot[0]))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((top[i], bot[i], bot[ni], top[ni]))


def build_bifrost_rune():
    """
    Sculpts an authentic 3D Norse Bifrost / Nine-Realms geometric rune disc (unit radius = 1.0):
      - Concentric etched Bifrost rings
      - 8-way Yggdrasil compass spokes with Norse Vegvisir / chevron tines
      - Outer triangular runic wedges
    """
    bm = bmesh.new()
    add_ring(bm, 0.94, 1.00, 0.0, segs=64, thick=0.015)
    add_ring(bm, 0.72, 0.76, 0.01, segs=56, thick=0.013)
    add_ring(bm, 0.36, 0.40, 0.02, segs=40, thick=0.012)
    add_ring(bm, 0.12, 0.16, 0.03, segs=24, thick=0.012)

    # 8 radial Norse compass staves with angled rune branches!
    for i in range(8):
        a = (2.0 * math.pi * i) / 8.0
        ca, sa = math.cos(a), math.sin(a)
        add_bar(bm, (ca * 0.15, sa * 0.15), (ca * 0.96, sa * 0.96), hw=0.014, z0=0.01)
        # Norse chevron prongs at r=0.58 and r=0.84
        for r_pr, span in ((0.54, 0.14), (0.82, 0.12)):
            px, py = ca * r_pr, sa * r_pr
            for sgn in (-1.0, 1.0):
                a2 = a + sgn * 0.36
                add_bar(bm, (px, py), (math.cos(a2) * (r_pr + span), math.sin(a2) * (r_pr + span)), hw=0.010, z0=0.015)

    # Interlocking inner diamond knot
    for k in range(4):
        a0 = k * math.pi * 0.5 + math.pi * 0.25
        a1 = (k + 1) * math.pi * 0.5 + math.pi * 0.25
        add_bar(bm, (math.cos(a0) * 0.72, math.sin(a0) * 0.72), (math.cos(a1) * 0.72, math.sin(a1) * 0.72), hw=0.013, z0=-0.01)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("BifrostRuneMesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("BifrostRune", me)
    bpy.context.collection.objects.link(obj)
    export_mesh_npz(
        obj,
        os.path.join(ASSETS, "bifrost_rune_mesh.npz"),
        extra_attr_fn=lambda v, n: {"radial": np.clip(np.linalg.norm(v[:, :2], axis=1), 0.0, 1.1).astype(np.float32)},
    )
    return obj


def build_slash_arc():
    """
    Sculpts a razor-sharp curved 3D Sukuna Dismantle / Cleave crescent energy slash blade!
    Spans X in [-1.0 .. +1.0], bowed gracefully along Y with razor-tapered tips and bright leading edge.
    Extra attr `uv_blade`: (u = 0..1 along blade length, v = 0..1 leading razor edge -> trailing shock tail)
    """
    bm = bmesh.new()
    n_u = 28
    n_v = 5
    grid = []
    uvs = []
    for iu in range(n_u):
        u = iu / float(n_u - 1)  # 0..1 along length
        s = u * 2.0 - 1.0        # -1..1
        # Sharp tapered silhouette (zero width at tips, wide deadly crescent in middle!)
        taper = math.sin(u * math.pi) ** 1.25
        # Graceful curved katana arc
        x = s
        y_lead = 0.22 * (1.0 - s * s)
        z_bow = 0.14 * (1.0 - s * s)
        row = []
        for iv in range(n_v):
            v = iv / float(n_v - 1)  # 0 = razor leading edge, 1 = trailing energy wake
            y = y_lead - v * 0.24 * taper
            z = z_bow - v * 0.08 * taper
            vert = bm.verts.new((x, y, z))
            row.append(vert)
            uvs.append((u, v))
        grid.append(row)

    for iu in range(n_u - 1):
        for iv in range(n_v - 1):
            bm.faces.new((grid[iu][iv], grid[iu + 1][iv], grid[iu + 1][iv + 1], grid[iu][iv + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("SlashArcMesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("SlashArc", me)
    bpy.context.collection.objects.link(obj)
    for p in me.polygons:
        p.use_smooth = True

    uv_arr = np.array(uvs, dtype=np.float32)
    export_mesh_npz(
        obj,
        os.path.join(ASSETS, "slash_arc_mesh.npz"),
        extra_attr_fn=lambda v, n: {"uvs": uv_arr[:len(v)]},
    )
    return obj


def main():
    clear_scene()
    b = build_bifrost_rune()
    s = build_slash_arc()
    s.location = (2.6, 0.0, 0.0)
    blend_path = os.path.join(BLENDER_DIR, "vfx_pack_v5.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[BlenderV5] Saved editable Blender 5.3.1 project -> {blend_path}")


if __name__ == "__main__":
    main()
