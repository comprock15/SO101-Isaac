"""Read the embedded, textured triangle meshes of the registered GLB scene."""

import json
from pathlib import Path
import struct

import numpy as np


def registered_scene(path, ground_point, support_z):
    raw = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw)
    if magic != b"glTF" or version != 2 or length != len(raw):
        raise ValueError("Expected a complete glTF 2.0 binary scene.")
    document, binary = None, None
    offset = 12
    while offset < length:
        size, kind = struct.unpack_from("<II", raw, offset)
        chunk = raw[offset + 8:offset + 8 + size]
        if kind == 0x4E4F534A:
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size
    if document is None or binary is None:
        raise ValueError("Registered GLB must embed both JSON and mesh buffers.")

    def view_bytes(index):
        view = document["bufferViews"][index]
        if view.get("buffer", 0) != 0:
            raise ValueError("External GLB buffers are unsupported.")
        start = view.get("byteOffset", 0)
        return binary[start:start + view["byteLength"]]

    def accessor(index):
        spec = document["accessors"][index]
        if "sparse" in spec or spec.get("normalized"):
            raise ValueError("Expected dense, unnormalized scene accessors.")
        dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[
            spec["componentType"]
        ])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[spec["type"]]
        view = document["bufferViews"][spec["bufferView"]]
        stride = view.get("byteStride", dtype.itemsize * width)
        return np.ndarray(
            (spec["count"], width), dtype=dtype,
            buffer=view_bytes(spec["bufferView"]),
            offset=spec.get("byteOffset", 0),
            strides=(stride, dtype.itemsize),
        ).copy()

    translation = np.r_[-np.asarray(ground_point, dtype=float)[:2],
                        support_z - ground_point[2]]
    alignment = np.eye(4)
    alignment[:3, 3] = translation
    meshes = []

    def visit(index, parent):
        node = document["nodes"][index]
        if any(key in node for key in ("translation", "rotation", "scale")):
            raise ValueError("Registered scene nodes must use baked matrix transforms.")
        local = np.asarray(node.get("matrix", np.eye(4).ravel()), float).reshape(4, 4).T
        transform = parent @ local
        if "mesh" in node:
            for primitive in document["meshes"][node["mesh"]]["primitives"]:
                if primitive.get("mode", 4) != 4:
                    raise ValueError("Registered scene must contain triangle meshes.")
                positions = accessor(primitive["attributes"]["POSITION"])
                points = positions @ transform[:3, :3].T + transform[:3, 3]
                uv = accessor(primitive["attributes"]["TEXCOORD_0"])
                # glTF images start at the upper left; USD texture UVs start below.
                uv[:, 1] = 1 - uv[:, 1]
                indices = accessor(primitive["indices"]).ravel().astype(np.int32)
                if len(indices) % 3 or indices.max() >= len(points):
                    raise ValueError("Invalid triangle indices in registered scene.")
                material = document["materials"][primitive["material"]]
                pbr = material["pbrMetallicRoughness"]
                texture = document["textures"][pbr["baseColorTexture"]["index"]]
                image = document["images"][texture["source"]]
                if image.get("mimeType") != "image/png":
                    raise ValueError("Expected embedded PNG scene textures.")
                meshes.append({
                    "name": node.get("name", f"mesh_{index}"),
                    "points": points.astype(np.float32),
                    "indices": indices,
                    "uv": uv.astype(np.float32),
                    "texture": view_bytes(image["bufferView"]),
                    "double_sided": material.get("doubleSided", False),
                    # The context texture already contains the captured room lighting.
                    "unlit": node.get("name") == "visual_context",
                })
        for child in node.get("children", []):
            visit(child, transform)

    for node in document["scenes"][document.get("scene", 0)]["nodes"]:
        visit(node, alignment)
    if not meshes:
        raise ValueError("Registered scene has no textured geometry.")
    return meshes


def add_registered_scene(
    stage, glb_path, ground_point, support_z, cache, camera=None, background_image=None,
    brightness_scale=1.0, root="/World",
):
    """Author visual scene geometry in the same world frame as the table collider."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    meshes = registered_scene(glb_path, ground_point, support_z)
    if camera is not None and background_image is not None:
        # Fill the scan's subpixel outer gaps with the registered source image.
        # Keep this behind all 3D geometry so the real tabletop receives shadows
        # and wrist parallax continues to come from the registered meshes.
        width, height = camera["width"], camera["height"]
        pixels = np.array([[-32, -32], [width + 32, -32],
                           [width + 32, height + 32], [-32, height + 32]], float)
        rays = np.column_stack(((pixels[:, 0] - camera["cx"]) / camera["fx"],
                                (pixels[:, 1] - camera["cy"]) / camera["fy"],
                                np.ones(4)))
        pose = np.asarray(camera["camera_opencv_to_world"], float)
        shift = np.r_[-np.asarray(ground_point)[:2], support_z - ground_point[2]]
        points = (3.0 * rays) @ pose[:3, :3].T + pose[:3, 3] + shift
        uv = pixels / [width, height]
        uv[:, 1] = 1 - uv[:, 1]
        meshes.append({
            "name": "source_image_fill", "points": points.astype(np.float32),
            "indices": np.array([0, 1, 2, 0, 2, 3], np.int32),
            "uv": uv.astype(np.float32),
            "texture": Path(background_image).read_bytes(),
            "double_sided": True, "unlit": True,
        })
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for index, data in enumerate(meshes):
        path = f"{root}/photogrammetric_scene/mesh_{index}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(data["points"]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(data["indices"]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(
            np.full(len(data["indices"]) // 3, 3, dtype=np.int32)
        ))
        mesh.CreateDoubleSidedAttr(data["double_sided"])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if data.get("unlit"):
            # Scanned room lighting is baked into the texture. Its ragged seam
            # must not cast a second row of dark fragments onto the flat table.
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "doNotCastShadows", Sdf.ValueTypeNames.Bool
            ).Set(True)
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        uv.Set(Vt.Vec2fArray.FromNumpy(data["uv"]))
        texture_path = cache / f"texture_{index}.png"
        if not texture_path.exists() or texture_path.read_bytes() != data["texture"]:
            texture_path.write_bytes(data["texture"])
        material = UsdShade.Material.Define(stage, path + "_material")
        reader = UsdShade.Shader.Define(stage, path + "_st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture = UsdShade.Shader.Define(stage, path + "_texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(str(texture_path.resolve()))
        )
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        if data.get("unlit"):
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                (brightness_scale, brightness_scale, brightness_scale, 1.0)
            )
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.GetOutput("result")
        )
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface = UsdShade.Shader.Define(stage, path + "_surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        color_input = "emissiveColor" if data.get("unlit") else "diffuseColor"
        surface.CreateInput(color_input, Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.GetOutput("rgb")
        )
        if data.get("unlit"):
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0, 0, 0))
            # Display the captured room without reflecting the simulated robot.
            surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            surface.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0, 0, 0))
            surface.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.0)
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(surface.GetOutput("surface"))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return meshes
