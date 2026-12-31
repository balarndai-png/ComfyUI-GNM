from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

import folder_paths

from .AILab_utils import get_device
from ..gnm_core.body_fitter import _extract_head_anchors, head_into_body_camera, unified_mhr_head_topology
from ..gnm_core.body_model import GNMBodyTorch
from ..gnm_core.pipeline import get_head_model
from ..gnm_core.renderer import MeshTopology, RenderOptions

# GNM camera space is X right, Y down, Z forward. GLB / OBJ / BVH use Y up.
FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _hold_invalid(valid: np.ndarray) -> np.ndarray:
    """Frame index map: lost frames repeat the last good frame."""
    good = np.flatnonzero(valid)
    if len(good) == 0:
        raise ValueError("This person has no valid frames.")
    pos = np.searchsorted(good, np.arange(len(valid)), side="right") - 1
    return good[np.clip(pos, 0, None)]


def _compact(verts: np.ndarray, faces: np.ndarray):
    used = np.unique(faces)
    remap = np.zeros(verts.shape[1], dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[:, used], remap[faces]


# ---------------------------------------------------------------- geometry

def _track_mesh(data, tr, device):
    """Return (T, V, 3) camera-space vertices and (F, 3) triangles for one person."""
    if data.variant == "gnm_body_v4":
        body = GNMBodyTorch(device=device)
        verts = _np(body.skin_vertices(tr.identity, tr.expression, tr.rotations, tr.translation,
                                       bone_aligned=data.rotation_frame == "bone_aligned"))
        return verts, body.mesh_topology().triangles

    head = get_head_model(device=device)

    if data.variant == "mhr_merge_v4":
        bp = tr.body_params
        bverts = np.asarray(bp["verts"], np.float32)
        topo = MeshTopology.from_head(head)
        ids = topo.select_triangle_ids(RenderOptions(head_cut="head_and_neck"))
        tv = topo.template
        neck = (tv[:, 1] >= 0.15) & ~((tv[:, 1] < 0.175) & (np.abs(tv[:, 0]) > 0.072))
        ids = ids[neck[topo.triangles[ids]].all(axis=1)]
        extr = np.asarray(bp.get("extrinsics", np.eye(4)), np.float32)
        hverts = _np(head.evaluate_cam_vertices(tr.identity, tr.expression, tr.rotations, tr.translation, extr))
        head_z = None
        if "face_z" in bp:
            a = _extract_head_anchors(hverts, head)
            head_z = (a["nose"][:, 2] + a["left_eye"][:, 2] + a["right_eye"][:, 2]) / 3.0
        hverts = head_into_body_camera(
            hverts,
            float(np.asarray(bp.get("head_fx", [data.camera.fx])).reshape(-1)[0]),
            bverts,
            np.asarray(bp["focal"], np.float32),
            np.asarray(bp["head_mask"], bool) if "head_mask" in bp else None,
            head_face_z=head_z,
            body_face_z=np.asarray(bp["face_z"], np.float32) if "face_z" in bp else None,
        )
        merged = unified_mhr_head_topology(np.asarray(bp["faces"], np.int32),
                                           np.asarray(bp["template"], np.float32), topo, ids)
        return np.concatenate([bverts, hverts], axis=1), merged.triangles

    verts = _np(head.evaluate_cam_vertices(tr.identity, tr.expression, tr.rotations, tr.translation,
                                           data.camera.extrinsics))
    topo = MeshTopology.from_head(head)
    return verts, topo.triangles[topo.select_triangle_ids(RenderOptions(head_cut="full"))]


def _track_skeleton(data, tr, device):
    """Return names, parents, rest joints (J,3), world rotations (T,J,3,3), positions (T,J,3)."""
    if data.variant == "mhr_merge_v4":
        raise ValueError(
            "Bones are not stored by body_engine=mhr_merge. In the GNM node, open Advanced, "
            "set body_engine to gnm_body, and run again. Or set export to 'mesh'."
        )
    identity = np.asarray(tr.identity, np.float32)
    if identity.ndim == 2:
        identity = identity[0]
    idn = torch.from_numpy(identity.reshape(1, -1).copy()).to(device)
    rot = torch.from_numpy(np.asarray(tr.rotations, np.float32).copy()).to(device)
    trans = torch.from_numpy(np.asarray(tr.translation, np.float32).copy()).to(device)

    with torch.no_grad():
        if data.variant == "gnm_body_v4":
            model = GNMBodyTorch(device=device)
            R, p, _, _ = model.forward_kinematics(
                idn[0], rot, trans, bone_aligned=data.rotation_frame == "bone_aligned")
            rest = model.bind_joints(idn[0])
            extr = np.eye(4, dtype=np.float32)
        else:
            model = get_head_model(device=device)
            expr = torch.from_numpy(np.asarray(tr.expression, np.float32).copy()).to(device)
            _, jt, _ = model.forward(idn, expr, rot, trans)
            R, p = jt[..., :3, :3], jt[..., :3, 3]
            rest = model.joint_positions_bind_pose(idn)[0]
            extr = np.asarray(data.camera.extrinsics, np.float32)

    R, p, rest = _np(R), _np(p), _np(rest)
    R = np.einsum("ij,tkjl->tkil", extr[:3, :3], R)
    p = p @ extr[:3, :3].T + extr[:3, 3]
    names = [n.replace(" ", "_") for n in model.joint_names]
    return names, list(model.parents), rest, R, p


# ---------------------------------------------------------------- writers

def _write_obj_sequence(folder: Path, verts: np.ndarray, faces: np.ndarray):
    folder.mkdir(parents=True, exist_ok=True)
    face_text = "".join("f %d %d %d\n" % tuple(f) for f in faces + 1)
    for t, v in enumerate(verts):
        with open(folder / f"frame_{t:05d}.obj", "w") as fh:
            fh.write("".join("v %.6f %.6f %.6f\n" % tuple(x) for x in v))
            fh.write(face_text)


# sRGB colours for parts of the head. Later entries win where groups overlap.
SKIN_RGB = (0.66, 0.47, 0.38)
PART_COLORS = (
    ("upper_lip", (0.62, 0.34, 0.32)), ("lower_lip", (0.62, 0.34, 0.32)),
    ("mouth_sock", (0.25, 0.08, 0.08)), ("upper_teeth_and_gums", (0.70, 0.36, 0.37)),
    ("lower_teeth_and_gums", (0.70, 0.36, 0.37)), ("gums", (0.70, 0.36, 0.37)),
    ("tongue", (0.68, 0.33, 0.35)), ("teeth", (0.90, 0.87, 0.79)),
    ("scleras", (0.90, 0.89, 0.87)), ("irises", (0.30, 0.17, 0.08)), ("pupils", (0.02, 0.02, 0.02)),
)


def _part_colors(topo: MeshTopology) -> np.ndarray:
    """Linear RGB per vertex, as glTF expects."""
    col = np.tile(np.array(SKIN_RGB, np.float32), (len(topo.template), 1))
    for group, rgb in PART_COLORS:
        if group in topo.groups:
            col[topo.groups[group]] = rgb
    return np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4).astype(np.float32)


class _Glb:
    def __init__(self):
        self.blob = bytearray()
        self.gltf = {"asset": {"version": "2.0", "generator": "GNM Export"}, "scene": 0,
                     "bufferViews": [], "accessors": []}

    def view(self, raw: bytes, target=None) -> int:
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        v = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(raw)}
        if target:
            v["target"] = target
        self.gltf["bufferViews"].append(v)
        self.blob.extend(raw)
        return len(self.gltf["bufferViews"]) - 1

    def add(self, arr, ctype, kind, minmax=False, target=None) -> int:
        acc = {"bufferView": self.view(arr.tobytes(), target), "componentType": ctype,
               "count": len(arr), "type": kind}
        if minmax:
            flat = arr.reshape(len(arr), -1)
            acc["min"], acc["max"] = flat.min(0).tolist(), flat.max(0).tolist()
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def save(self, path: Path):
        self.blob.extend(b"\0" * (-len(self.blob) % 4))
        self.gltf["buffers"] = [{"byteLength": len(self.blob)}]
        js = json.dumps(self.gltf, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(self.blob)))
            fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            fh.write(struct.pack("<II", len(self.blob), 0x004E4942))
            fh.write(self.blob)


def _mesh(glb: _Glb, base, faces, targets, colors=None, uv=None, skin_faces=None, png=None, extra=None):
    """Add one mesh. With a texture, skin_faces (bool per face) get the textured material."""
    attrs = {"POSITION": glb.add(base.astype("<f4"), 5126, "VEC3", True, 34962)}
    attrs.update(extra or {})
    if colors is not None:
        attrs["COLOR_0"] = glb.add(colors.astype("<f4"), 5126, "VEC3", False, 34962)
    plain = {"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.65}, "doubleSided": True}
    materials = [dict(plain, name="gnm_colors")]
    groups = [(faces, 0)]
    if png is not None:
        attrs["TEXCOORD_0"] = glb.add(uv.astype("<f4"), 5126, "VEC2", False, 34962)
        glb.gltf["images"] = [{"bufferView": glb.view(png), "mimeType": "image/png"}]
        glb.gltf["textures"] = [{"source": 0}]
        materials.append({"name": "gnm_skin", "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.65}})
        groups = [(faces[~skin_faces], 0), (faces[skin_faces], 1)]
    morphs = [{"POSITION": glb.add(d.astype("<f4"), 5126, "VEC3", True, 34962)} for d in targets]
    prims = []
    for f, mat in groups:
        if len(f):
            prim = {"attributes": attrs, "material": mat,
                    "indices": glb.add(f.astype("<u4").reshape(-1), 5125, "SCALAR", False, 34963)}
            if morphs:
                prim["targets"] = morphs
            prims.append(prim)
    glb.gltf["materials"] = materials
    mesh = {"primitives": prims}
    if morphs:
        mesh["weights"] = [0.0] * len(morphs)
    glb.gltf["meshes"] = [mesh]
    return mesh


def _write_glb(path: Path, verts: np.ndarray, faces: np.ndarray, fps: float, colors=None):
    """Baked animation (body modes): frame 0 is the base, later frames are shape keys."""
    T = len(verts)
    glb = _Glb()
    _mesh(glb, verts[0], faces, (verts[t] - verts[0] for t in range(1, T)), colors=colors)
    glb.gltf.update(scenes=[{"nodes": [0]}], nodes=[{"mesh": 0, "name": "gnm_mesh"}])
    if T > 1:
        weights = np.zeros((T, T - 1), "<f4")
        weights[np.arange(1, T), np.arange(T - 1)] = 1.0
        times = glb.add((np.arange(T) / fps).astype("<f4"), 5126, "SCALAR", True)
        glb.gltf["animations"] = [{
            "samplers": [{"input": times, "output": glb.add(weights.reshape(-1), 5126, "SCALAR")}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]}]
    glb.save(path)


def _smooth(x: np.ndarray, sigma: float, shots) -> np.ndarray:
    """Gaussian smoothing over time that never blends across a scene cut."""
    if sigma <= 0 or len(x) < 3:
        return x
    cuts = sorted({0, len(x), *(int(c) for c in shots if 0 < int(c) < len(x))})
    out = x.copy()
    for a, b in zip(cuts[:-1], cuts[1:]):
        out[a:b] = gaussian_filter1d(x[a:b], sigma, axis=0, mode="nearest")
    return out


def _write_rigged_head(path: Path, data, tr, frames, fps: float, device, uv_texture=None,
                       smoothing: float = 0.0, tongue_strength: float = 1.0,
                       head_motion: str = "shape_keys"):
    """Face mode: neutral mesh + named expression shape keys + 4 skinned, animated joints."""
    head = get_head_model(device=device)
    topo = MeshTopology.from_head(head)
    faces = topo.triangles[topo.select_triangle_ids(RenderOptions(head_cut="full"))]
    identity = np.asarray(tr.identity, np.float32).reshape(-1)
    V, J, T = head.num_vertices, head.num_joints, len(frames)
    bind = head.template_np + (identity @ head.id_basis_np.reshape(len(identity), -1)).reshape(V, 3)
    with torch.no_grad():
        joints = _np(head.joint_positions_bind_pose(torch.from_numpy(identity[None].copy()).to(device))[0])

    # One output vertex per (vertex, uv) pair, so texture seams stay sharp.
    png = uv = skin_faces = None
    if uv_texture is not None and topo.triangle_uvs is not None:
        corner_uv = topo.triangle_uvs[topo.select_triangle_ids(RenderOptions(head_cut="full"))]
        skin_faces = topo.triangle_udims[topo.select_triangle_ids(RenderOptions(head_cut="full"))] == 1001
        corner_uv = np.where(skin_faces[:, None, None], corner_uv, 0.0)
        keys = np.concatenate([faces.reshape(-1, 1), corner_uv.reshape(-1, 2)], axis=1)
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        src = uniq[:, 0].astype(np.int64)
        uv = np.stack([uniq[:, 1], 1.0 - uniq[:, 2]], axis=1)
        faces = inverse.reshape(-1, 3)
        img = (_np(uv_texture[0])[..., :3].clip(0, 1) * 255 + 0.5).astype(np.uint8)
        png = cv2.imencode(".png", np.ascontiguousarray(img[..., ::-1]))[1].tobytes()
    else:
        src, inverse = np.unique(faces, return_inverse=True)
        faces = inverse.reshape(-1, 3)

    colors = _part_colors(topo)[src]
    if png is not None:
        colors[np.unique(faces[skin_faces])] = 1.0

    quat = Rotation.from_rotvec(np.asarray(tr.rotations, np.float32)[frames].reshape(-1, 3)).as_quat()
    quat = quat.reshape(T, J, 4)
    for t in range(1, T):  # keep neighbouring quaternions on the same side before averaging
        quat[t] *= np.where((quat[t] * quat[t - 1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    quat = _smooth(quat, smoothing, data.shots)
    local = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(T, J, 3, 3)
    translation = _smooth(np.asarray(tr.translation, np.float32)[frames], smoothing, data.shots)

    names = list(head.expression_names)
    expression = _smooth(np.asarray(tr.expression, np.float32)[frames], smoothing, data.shots).copy()
    tongue = [i for i, n in enumerate(names) if "tongue" in n.lower()]
    if tongue_strength != 1.0 and not tongue:
        print("[ComfyUI-GNM] No expression is named 'tongue'; tongue_strength has no effect.", flush=True)
    expression[:, tongue] *= tongue_strength
    weights = [expression]
    targets = [head.expr_basis_np[e][src] for e in range(head.expression_dim)]

    if head_motion == "shape_keys":
        _write_head_without_bones(path, head, data, identity, bind, src, faces, names, weights[0], local,
                                  translation, colors, uv, skin_faces, png, fps, device)
        return

    # Pose-dependent vertex corrections, exported as extra keys so the result matches GNM.
    if head.pose_correctives is not None:
        pcr = _np(head.pose_correctives).reshape(J * 9, V, 3)
        feats = (local - np.eye(3)).reshape(T, J * 9).astype(np.float32)
        used = [k for k in range(J * 9) if np.abs(pcr[k]).max() > 1e-7]
        targets += [pcr[k][src] for k in used]
        names += [f"pose_corr_{k:02d}" for k in used]
        weights.append(feats[:, used])
    weights = np.concatenate(weights, axis=1).astype("<f4")

    # Blender's importer sizes shape key sliders from the default and first-frame values only,
    # so later frames get clipped. Keep every value at 1.0 or below (stronger keys are rescaled)
    # and pass each key's lowest value as its default, which widens the negative side.
    scale = np.maximum(weights.max(axis=0), 1.0)
    weights = (weights / scale).astype("<f4")
    targets = [t * k for t, k in zip(targets, scale)]
    lowest = np.minimum(weights.min(axis=0), 0.0)

    skin = _np(head.skinning_weights).T[src].astype(np.float32)  # (V, J)
    order = np.argsort(-skin, axis=1)[:, :4]
    w4 = np.take_along_axis(skin, order, axis=1)
    order = np.where(w4 > 0, order, 0)
    pad = 4 - w4.shape[1]
    w4 = np.pad(w4, ((0, 0), (0, pad)))
    order = np.pad(order, ((0, 0), (0, pad)))
    w4 /= np.maximum(w4.sum(1, keepdims=True), 1e-8)

    glb = _Glb()
    extra = {"JOINTS_0": glb.add(order.astype("<u1"), 5121, "VEC4", False, 34962),
             "WEIGHTS_0": glb.add(w4.astype("<f4"), 5126, "VEC4", False, 34962)}
    mesh = _mesh(glb, bind[src], faces, targets, colors, uv, skin_faces, png, extra)
    mesh["extras"] = {"targetNames": names}
    mesh["weights"] = lowest.tolist()

    # Joint nodes are 0..J-1, the mesh node is J.
    parents = list(head.parents)
    nodes = []
    for j in range(J):
        off = joints[j] - (joints[parents[j]] if parents[j] >= 0 else 0.0)
        node = {"name": head.joint_names[j], "translation": off.tolist()}
        kids = [c for c in range(J) if parents[c] == j]
        if kids:
            node["children"] = kids
        nodes.append(node)
    nodes.append({"name": "gnm_head", "mesh": 0, "skin": 0})
    ibm = np.tile(np.eye(4, dtype="<f4"), (J, 1, 1))
    ibm[:, :3, 3] = -joints
    ibm = ibm.transpose(0, 2, 1).reshape(J, 16).copy()  # column-major
    root = parents.index(-1)
    glb.gltf.update(nodes=nodes, scenes=[{"nodes": [root, J]}],
                    skins=[{"joints": list(range(J)), "skeleton": root,
                            "inverseBindMatrices": glb.add(ibm, 5126, "MAT4")}])

    # Root carries the move into camera space; children keep their local rotations.
    extr = np.asarray(data.camera.extrinsics, np.float32)
    to_world = FLIP @ extr[:3, :3]
    root_pos = (joints[root] + translation) @ to_world.T + FLIP @ extr[:3, 3]
    local[:, root] = to_world @ local[:, root]

    times = glb.add((np.arange(T) / fps).astype("<f4"), 5126, "SCALAR", True)
    samplers, channels = [], []

    def animate(node, key, values, kind):
        samplers.append({"input": times, "output": glb.add(values.astype("<f4"), 5126, kind)})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": key}})

    for j in range(J):
        q = Rotation.from_matrix(local[:, j]).as_quat()
        for t in range(1, T):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        animate(j, "rotation", q, "VEC4")
    animate(root, "translation", root_pos, "VEC3")
    animate(J, "weights", weights.reshape(-1), "SCALAR")
    glb.gltf["animations"] = [{"name": "gnm_capture", "samplers": samplers, "channels": channels}]
    glb.save(path)


def _write_head_without_bones(path, head, data, identity, bind, src, faces, names, expression, local,
                              translation, colors, uv, skin_faces, png, fps, device):
    """Named expression keys plus one head-motion key per frame. No armature needed in Blender."""
    T, J = len(expression), local.shape[1]
    expression = expression.astype(np.float32)
    rotvec = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(T, J, 3).astype(np.float32)
    posed = _np(head.evaluate_cam_vertices(identity, expression, rotvec, translation.astype(np.float32),
                                           np.asarray(data.camera.extrinsics, np.float32)))
    posed = posed[:, src] @ FLIP.T

    basis = head.expr_basis_np[:, src]
    scale = np.maximum(expression.max(axis=0), 1.0)
    values = expression / scale
    base = bind[src].astype(np.float32)
    # The rest head stays upright and sits where the captured head is on average.
    base = base + (posed.mean(axis=(0, 1)) - base.mean(axis=0))
    # What is left after the expressions is the head, neck and eye movement of each frame.
    motion = [posed[t] - base - np.tensordot(expression[t], basis, axes=1) for t in range(T)]
    targets = [basis[e] * scale[e] for e in range(len(scale))] + motion
    weights = np.concatenate([values, np.eye(T, dtype=np.float32)], axis=1)

    glb = _Glb()
    mesh = _mesh(glb, base, faces, targets, colors, uv, skin_faces, png)
    mesh["extras"] = {"targetNames": names + [f"head_motion_{t:05d}" for t in range(T)]}
    mesh["weights"] = np.minimum(weights.min(axis=0), 0.0).tolist()
    glb.gltf.update(nodes=[{"mesh": 0, "name": "gnm_head"}], scenes=[{"nodes": [0]}])
    times = glb.add((np.arange(T) / fps).astype("<f4"), 5126, "SCALAR", True)
    glb.gltf["animations"] = [{
        "name": "gnm_capture",
        "samplers": [{"input": times, "output": glb.add(weights.astype("<f4").reshape(-1), 5126, "SCALAR")}],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]}]
    glb.save(path)


def _write_bvh(path: Path, names, parents, rest, R, p, fps: float, scale: float):
    J, T = len(names), len(p)
    children = [[c for c in range(J) if parents[c] == j] for j in range(J)]
    roots = [j for j in range(J) if parents[j] < 0]
    if len(roots) != 1:
        raise ValueError("Expected a skeleton with exactly one root joint.")
    order, lines = [], ["HIERARCHY"]

    def walk(j, depth):
        pad = "  " * depth
        order.append(j)
        is_root = parents[j] < 0
        off = np.zeros(3) if is_root else (rest[j] - rest[parents[j]]) * scale
        lines.append(f"{pad}{'ROOT' if is_root else 'JOINT'} {names[j]}")
        lines.append(pad + "{")
        lines.append(f"{pad}  OFFSET {off[0]:.6f} {off[1]:.6f} {off[2]:.6f}")
        pre = "6 Xposition Yposition Zposition" if is_root else "3"
        lines.append(f"{pad}  CHANNELS {pre} Zrotation Xrotation Yrotation")
        for c in children[j]:
            walk(c, depth + 1)
        if not children[j]:
            lines.extend([f"{pad}  End Site", f"{pad}  {{", f"{pad}    OFFSET 0.0 {0.02 * scale:.6f} 0.0", f"{pad}  }}"])
        lines.append(pad + "}")

    walk(roots[0], 0)

    world = np.einsum("ij,tkjl->tkil", FLIP, R)
    root_pos = (p[:, roots[0]] @ FLIP.T) * scale
    angles = np.zeros((T, J, 3))
    for j in range(J):
        local = world[:, j] if parents[j] < 0 else np.einsum("tji,tjk->tik", world[:, parents[j]], world[:, j])
        euler = Rotation.from_matrix(local).as_euler("ZXY")
        angles[:, j] = np.degrees(np.unwrap(euler, axis=0))

    lines += ["MOTION", f"Frames: {T}", f"Frame Time: {1.0 / fps:.8f}"]
    for t in range(T):
        row = list(root_pos[t]) + [a for j in order for a in angles[t, j]]
        lines.append(" ".join(f"{v:.6f}" for v in row))
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- node

class AILab_GNM_Export:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "gnm_data": ("GNM_DATA",),
                "export": (["mesh_and_bones", "mesh", "bones"],),
                "mesh_format": (["glb", "obj_sequence"],),
                "filename_prefix": ("STRING", {"default": "gnm_export"}),
                "fps": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 240.0, "step": 0.001}),
            },
            "optional": {
                "bvh_scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1000.0,
                                        "tooltip": "1 = meters (matches the GLB). 100 = centimeters."}),
                "uv_texture": ("IMAGE", {"tooltip": "UV_TEXTURE from GNM Texture Bake. Face mode GLB only."}),
                "smoothing": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                                        "tooltip": "Removes jitter (in frames). 0 = raw capture. Face mode GLB only."}),
                "tongue_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "Lower this if the tongue is wrong. Face mode GLB only."}),
                "head_motion": (["shape_keys", "bones"], {"tooltip": "shape_keys: head moves without an armature. "
                                                                    "bones: rigged with 4 joints. Face mode GLB only."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("folder",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "🧪AILab/👤GNM"

    def run(self, gnm_data, export, mesh_format, filename_prefix, fps, bvh_scale=1.0, uv_texture=None,
            smoothing=1.0, tongue_strength=1.0, head_motion="shape_keys"):
        if not gnm_data.tracks:
            raise ValueError("No person was detected, nothing to export.")
        device = get_device()
        full, name, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        out = Path(full) / f"{name}_{counter:05d}_"
        out.mkdir(parents=True, exist_ok=True)

        for i, tr in enumerate(gnm_data.tracks):
            frames = _hold_invalid(np.asarray(tr.valid, bool))
            # Bones first, so an unsupported setup fails before the slow mesh writing.
            if export in ("bones", "mesh_and_bones"):
                names, parents, rest, R, p = _track_skeleton(gnm_data, tr, device)
                _write_bvh(out / f"person{i}_bones.bvh", names, parents, rest,
                           R[frames], p[frames], fps, bvh_scale)
            if export in ("mesh", "mesh_and_bones"):
                if mesh_format == "glb" and gnm_data.variant == "gnm_head_v4":
                    _write_rigged_head(out / f"person{i}_mesh.glb", gnm_data, tr, frames, fps,
                                       device, uv_texture, smoothing, tongue_strength,
                                       head_motion)
                    continue
                verts, faces = _track_mesh(gnm_data, tr, device)
                faces = np.asarray(faces, np.int64)
                used = np.unique(faces)
                colors = None
                if gnm_data.variant != "gnm_body_v4":
                    colors = _part_colors(MeshTopology.from_head(get_head_model(device=device)))
                    if gnm_data.variant == "mhr_merge_v4":
                        body_n = verts.shape[1] - len(colors)
                        skin = ((np.array(SKIN_RGB, np.float32) + 0.055) / 1.055) ** 2.4
                        colors = np.concatenate([np.tile(skin, (body_n, 1)), colors])
                    colors = colors[used]
                verts, faces = _compact(verts[frames], faces)
                verts = (verts @ FLIP.T).astype(np.float32)
                if mesh_format == "glb":
                    _write_glb(out / f"person{i}_mesh.glb", verts, faces, fps, colors)
                else:
                    _write_obj_sequence(out / f"person{i}_obj", verts, faces)

        print(f"[ComfyUI-GNM] Exported to {out}", flush=True)
        return {"ui": {"text": [str(out)]}, "result": (str(out),)}


NODE_CLASS_MAPPINGS = {"AILab_GNM_Export": AILab_GNM_Export}
NODE_DISPLAY_NAME_MAPPINGS = {"AILab_GNM_Export": "GNM Export (Mesh / Bones)"}
