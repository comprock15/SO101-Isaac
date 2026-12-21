"""Isaac Sim 5.1 environment. Import only after constructing SimulationApp."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .assets import fetch, robot_urdf, sha256, prepare_import_urdf
from .config import ROOT, JOINTS, PROTOCOL
from .kinematics import Kinematics
from .metrics import SuccessTracker


def camera_quaternion(position, target):
    back = np.asarray(position, float) - target
    back /= np.linalg.norm(back)
    # World vertical is Z. For the near-vertical front camera, use world Y
    # as the image-up reference to avoid a singular look direction.
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(up, back)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return Rotation.from_matrix(np.column_stack((right, up, back))).as_quat()[
        [3, 0, 1, 2]
    ]


def convert_robot(data_dir):
    """Import pinned URDF with fixed base and convex decomposition, without GPU physics."""
    import omni.kit.commands
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Usd, UsdPhysics, UsdGeom

    lock = fetch(data_dir, ("robot",), offline=True)
    target = Path(data_dir).resolve() / "converted/so101.usd"
    meta = target.with_suffix(".json")
    recipe = {
        "revision": lock["robot"]["revision"],
        "isaac": lock["isaac_image"],
        "simulator_lock_sha256": sha256(ROOT / "requirements-simulator.lock"),
        "recipe_version": 2,
        "fixed_base": True,
        "remove_empty_tcp_rigid_body": True,
        "convex_decomposition": True,
        "merge_fixed_joints": True,
        "self_collision": False,
    }
    if target.exists() and meta.exists():
        recorded = json.loads(meta.read_text())
        if recorded["recipe"] == recipe and all(
            (target.parent / name).is_file() and sha256(target.parent / name) == digest
            for name, digest in recorded["files"].items()
        ):
            return target
    target.parent.mkdir(parents=True, exist_ok=True)
    source = prepare_import_urdf(data_dir, target.parent / "urdf/so101.urdf")
    enable_extension("isaacsim.asset.importer.urdf")
    ok, config = omni.kit.commands.execute("URDFCreateImportConfig")
    if not ok:
        raise RuntimeError("Could not initialize the Isaac Sim URDF importer.")
    config.set_fix_base(True)
    config.set_merge_fixed_joints(True)
    config.set_self_collision(False)
    config.set_convex_decomp(True)
    config.set_create_physics_scene(False)
    config.set_make_default_prim(True)
    config.set_distance_scale(1.0)
    config.set_default_drive_strength(40.0)
    config.set_default_position_drive_damping(3.0)
    ok, _ = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(source),
        import_config=config,
        dest_path=str(target),
    )
    if not ok or not target.exists():
        raise RuntimeError("URDF import failed; see the Isaac Sim log.")
    stage = Usd.Stage.Open(str(target))
    if not stage or not stage.GetDefaultPrim():
        raise RuntimeError("Converted robot has no default prim.")
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    revolute = [p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint)]
    meshes = sum(p.IsA(UsdGeom.Mesh) for p in prims)
    collisions = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)
    if (
        set(revolute) != set(JOINTS)
        or len(revolute) != 6
        or meshes < 1
        or collisions < 1
    ):
        raise RuntimeError(
            "Converted asset is missing joints, visual meshes or collision shapes."
        )
    files = {
        str(p.relative_to(target.parent)): sha256(p)
        for p in target.parent.rglob("*")
        if p.is_file() and p != meta
    }
    meta.write_text(
        json.dumps(
            {
                "recipe": recipe,
                "files": files,
                "meshes": meshes,
                "collision_shapes": collisions,
            },
            indent=2,
        )
        + "\n"
    )
    return target



class Environment:
    """reset(seed), observe(), step(joint_targets), result(), close().

    Public observations contain exactly two RGB images, joint radians and task text.
    Physics advances at a fixed rate and pauses during policy inference.
    """

    def __init__(
        self, cfg, data_dir, *, world=None, root="/World", origin=None,
        defer_initialize=False, shared_lights=None,
    ):
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
        from isaacsim.core.api.materials import PhysicsMaterial, PreviewSurface
        from isaacsim.core.prims import SingleArticulation, RigidPrim, SingleXFormPrim
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.sensors.camera import Camera
        from pxr import UsdLux, UsdPhysics, PhysxSchema, Gf, UsdShade, UsdGeom, Sdf

        self.cfg = cfg
        self.root = root.rstrip("/")
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
        self.owns_world = world is None
        self.name_prefix = "" if self.root == "/World" else self.root.rsplit("/", 1)[-1] + "_"
        self.visual_variation = cfg.get("visual_variation", {})
        self.brightness_scale = float(self.visual_variation.get("brightness_scale", 1.0))
        self.ik = Kinematics(robot_urdf(data_dir), cfg)
        self.world = world if world is not None else World(
            stage_units_in_meters=1.0,
            physics_dt=1 / cfg["physics_hz"],
            rendering_dt=1 / cfg["control_hz"],
            backend="numpy",
            device="cpu",
        )
        physics = self.world.get_physics_context()
        physics.enable_gpu_dynamics(False)
        physics.set_broadphase_type("MBP")
        # Publish CPU physics poses to USD for rendering all environments.
        physics.enable_fabric(False)
        stage = self.world.stage
        if self.root != "/World":
            UsdGeom.Xform.Define(stage, self.root).AddTranslateOp().Set(
                Gf.Vec3d(*self.origin)
            )
        material = PhysicsMaterial(
            f"{self.root}/contact_material",
            static_friction=cfg["contact"]["static_friction"],
            dynamic_friction=cfg["contact"]["dynamic_friction"],
            restitution=0.0,
        )
        self.support_z = cfg["table"]["center"][2] + cfg["table"]["size"][2] / 2
        self.world.scene.add(
            FixedCuboid(
                f"{self.root}/table",
                name=f"{self.name_prefix}table",
                size=1,
                position=self.origin + np.array(cfg["table"]["center"]),
                scale=np.array(cfg["table"]["size"]),
                color=np.array(cfg["table"]["color"]),
                physics_material=material,
            )
        )
        scene_cfg = cfg.get("scene", {})
        if scene_cfg.get("scene_json"):
            from .scene_assets import add_registered_scene

            scene_path = ROOT / scene_cfg["scene_json"]
            scene = json.loads(scene_path.read_text())
            meshes = add_registered_scene(
                stage,
                scene_path.parent / Path(scene["background"]["registered"]).name,
                scene["groundplane_in_sim"]["point"],
                self.support_z,
                Path(data_dir) / "scenes/photogrammetric_scene",
                camera=scene["camera"],
                background_image=scene_path.parent.parent / "simulation/background.png",
                brightness_scale=self.brightness_scale,
                root=self.root,
            )
            tabletop = next(
                m["points"] for m in meshes if m["name"] == "planar_tabletop"
            )
            lo, hi = tabletop.min(axis=0), tabletop.max(axis=0)
            center = np.asarray(cfg["table"]["center"])
            size = np.asarray(cfg["table"]["size"])
            np.testing.assert_allclose((lo[:2] + hi[:2]) / 2, center[:2], atol=1e-5)
            np.testing.assert_allclose(hi[:2] - lo[:2], size[:2], atol=1e-5)
            np.testing.assert_allclose(tabletop[:, 2], self.support_z, atol=1e-5)
            # The textured 3D tabletop receives shadows from both cameras.
            # Its coincident support collider supplies the unchanged plane height.
            UsdGeom.Imageable(stage.GetPrimAtPath(f"{self.root}/table")).MakeInvisible()
        object_materials = {
            name: PreviewSurface(
                f"{self.root}/object_materials/{name}",
                name=f"{self.name_prefix}{name}_material",
                color=np.array(cfg[name]["color"]),
                roughness=float(cfg[name].get("roughness", 1.0)),
                metallic=0.0,
            )
            for name in ("cube", "target")
        }
        # The target is a visual marking; its top is flush with the support surface.
        self.target = self.world.scene.add(
            VisualCuboid(
                f"{self.root}/target",
                name=f"{self.name_prefix}target",
                size=1,
                position=self.origin + np.r_[cfg["target"]["center_xy"], self.support_z + 0.0001],
                scale=np.r_[cfg["target"]["size"], 0.0002],
                color=np.array(cfg["target"]["color"]),
                visual_material=object_materials["target"],
            )
        )
        self.cube = self.world.scene.add(
            DynamicCuboid(
                f"{self.root}/cube",
                name=f"{self.name_prefix}cube",
                size=cfg["cube"]["size"],
                position=self.origin + np.r_[
                    cfg["cube"]["xy_min"], self.support_z + cfg["cube"]["size"] / 2
                ],
                color=np.array(cfg["cube"]["color"]),
                visual_material=object_materials["cube"],
                mass=cfg["cube"]["mass"],
                physics_material=material,
            )
        )
        # A light cube needs enough velocity iterations to settle its table
        # contacts without residual angular jitter after the gripper releases.
        cube_body = PhysxSchema.PhysxRigidBodyAPI.Apply(
            stage.GetPrimAtPath(f"{self.root}/cube")
        )
        cube_body.CreateSolverPositionIterationCountAttr(32)
        cube_body.CreateSolverVelocityIterationCountAttr(8)
        asset = convert_robot(data_dir)
        add_reference_to_stage(str(asset), f"{self.root}/robot")
        SingleXFormPrim(
            f"{self.root}/robot", translation=np.array(cfg["robot"]["base_position"])
        )
        robot_prim = stage.GetPrimAtPath(f"{self.root}/robot")
        UsdGeom.Xformable(robot_prim).AddRotateZOp().Set(
            np.degrees(cfg["robot"].get("base_yaw_rad", 0.0))
        )
        # Imported meshes are instanceable. Make this single robot editable so
        # contact offsets and friction are applied to its actual collision shapes.
        while True:
            instances = [
                p
                for p in stage.Traverse()
                if str(p.GetPath()).startswith(f"{self.root}/robot") and p.IsInstance()
            ]
            if not instances:
                break
            for prim in instances:
                prim.SetInstanceable(False)
        # Override only the printed plastic in the composed scene. Keep the
        # checksum-verified source, converted asset and dark servos unchanged.
        printed_shader = UsdShade.Shader(
            stage.GetPrimAtPath(f"{self.root}/robot/Looks/material_a_d_printed/Shader")
        )
        printed_color = printed_shader.GetInput("diffuse_color_constant")
        if not printed_color:
            raise RuntimeError(
                "The locked SO-101 asset has no printed-plastic color input."
            )
        printed_color.Set(Gf.Vec3f(*cfg["robot"]["printed_color"]))
        printed_shader.CreateInput(
            "reflection_roughness_constant", Sdf.ValueTypeNames.Float
        ).Set(float(cfg["robot"].get("printed_roughness", 0.95)))
        links = {}
        articulation_path = None
        for prim in stage.Traverse():
            if not str(prim.GetPath()).startswith(self.root + "/"):
                continue
            if str(prim.GetPath()).startswith(f"{self.root}/robot"):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    links[prim.GetName()] = str(prim.GetPath())
                    PhysxSchema.PhysxRigidBodyAPI.Apply(
                        prim
                    ).CreateSolverPositionIterationCountAttr(16)
                    PhysxSchema.PhysxRigidBodyAPI.Apply(
                        prim
                    ).CreateSolverVelocityIterationCountAttr(4)
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    articulation_path = str(prim.GetPath())
                if prim.IsA(UsdPhysics.RevoluteJoint):
                    # The importer defaults to mass-normalized acceleration
                    # drives. Our gains and effort limits specify torque drives.
                    UsdPhysics.DriveAPI(prim, "angular").GetTypeAttr().Set("force")
                if prim.IsA(UsdPhysics.FixedJoint):
                    joint = UsdPhysics.FixedJoint(prim)
                    if not joint.GetBody0Rel().GetTargets():
                        joint.GetLocalPos0Attr().Set(
                            Gf.Vec3f(*(self.origin + cfg["robot"]["base_position"]))
                        )
                        # The world anchor must include the same yaw as FK.
                        # Otherwise physics rotates the base back to identity.
                        yaw = cfg["robot"].get("base_yaw_rad", 0.0)
                        joint.GetLocalRot0Attr().Set(
                            Gf.Quatf(float(np.cos(yaw / 2)), 0.0, 0.0,
                                     float(np.sin(yaw / 2)))
                        )
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                api.CreateContactOffsetAttr(cfg["contact"]["contact_offset"])
                api.CreateRestOffsetAttr(cfg["contact"]["rest_offset"])
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material.material, materialPurpose="physics"
                )
        if articulation_path is None:
            raise RuntimeError("Converted URDF has no articulation root.")
        self.robot = self.world.scene.add(
            SingleArticulation(articulation_path, name=f"{self.name_prefix}robot")
        )
        fingers = [links["gripper_link"], links["moving_jaw_so101_v1_link"]]
        self.contacts = self.world.scene.add(
            RigidPrim(
                f"{self.root}/cube",
                name=f"{self.name_prefix}cube_contacts",
                track_contact_forces=True,
                contact_filter_prim_paths_expr=fingers,
                max_contact_count=64,
                reset_xform_properties=False,
            )
        )
        if shared_lights is None:
            background_light = UsdLux.DomeLight.Define(
                stage, f"{self.root}/background_light"
            )
            background_intensity = self.visual_variation.get(
                "background_intensity", 250.0
            )
            bg_cfg = self.visual_variation.get("background_color", {})
            initial_background = bg_cfg.get("gray", [0.58, 0.59, 0.60])
            background_light.CreateIntensityAttr(float(background_intensity) * self.brightness_scale)
            background_light.CreateColorAttr(Gf.Vec3f(*initial_background))
            self.background_light = background_light

            light = UsdLux.DistantLight.Define(stage, f"{self.root}/key_light")
            base_intensity = self.visual_variation.get("base_intensity", 1000.0)
            base_light_color = self.visual_variation.get("light_color", {}).get(
                "base", [0.72, 0.76, 0.82]
            )
            light.CreateIntensityAttr(float(base_intensity) * self.brightness_scale)
            light.CreateColorAttr(Gf.Vec3f(*base_light_color))
            # Broad direct light and stronger neutral dome fill soften shadow edges
            # and lift the scanned background without losing table contact shadows.
            light.CreateAngleAttr(float(self.visual_variation.get("shadow_angle_deg", 20.0)))
            self.key_light = light
        else:
            self.background_light, self.key_light = shared_lights
        self.cube_color_variations = cfg["cube"].get(
            "color_variation", {"red": cfg["cube"]["color"]}
        )
        self.cube_color_variation_enabled = False
        self.lighting_variation_enabled = False
        self.cameras = {}
        for name in ("front", "wrist"):
            c = cfg["cameras"][name]
            parent = self.root if name == "front" else links[c["parent_link"]]
            cam = Camera(
                f"{parent}/{name}_camera",
                name=f"{self.name_prefix}{name}_camera",
                resolution=tuple(c.get("resolution", cfg["cameras"]["resolution"])),
            )
            cam.set_local_pose(
                translation=np.array(c["position"]),
                orientation=(
                    np.array(c["orientation_wxyz"])
                    if "orientation_wxyz" in c
                    else camera_quaternion(c["position"], c["look_at"])
                ),
                camera_axes="usd",
            )
            # Scale both optical lengths equally to avoid RTX's small-focal-length
            # clamp. Pinhole projection depends only on their ratio; DOF is off.
            cam.set_horizontal_aperture(
                100 * c.get("horizontal_aperture_m", cfg["cameras"]["horizontal_aperture_m"])
            )
            cam.set_focal_length(
                100 * c.get("focal_length_m", cfg["cameras"]["focal_length_m"])
            )
            cam.set_clipping_range(0.005, 10.0)
            self.cameras[name] = cam
        self.tracker = None
        self.ticks = 0
        self.clipped_actions = 0
        if not defer_initialize:
            self.world.reset()
            self.initialize()

    def initialize(self):
        """Initialize views after every scene has been added to the shared world."""
        from pxr import UsdGeom

        self.indices = np.array([self.robot.get_dof_index(name) for name in JOINTS])
        self._configure_drives()
        for name, cam in self.cameras.items():
            cam.initialize()
            cam.set_lens_aperture(0.0)
            intrinsic = self.cfg["cameras"][name].get("intrinsic")
            if intrinsic:
                # The source images are undistorted. Express their off-centre
                # pinhole model directly as a USD camera filmback, avoiding a
                # distortion postprocess that clips the shifted image edges.
                width, height = cam.get_resolution()
                lens = UsdGeom.Camera(cam.prim)
                focal = lens.GetFocalLengthAttr().Get()
                lens.GetHorizontalApertureAttr().Set(focal * width / intrinsic["fx"])
                lens.GetVerticalApertureAttr().Set(focal * height / intrinsic["fy"])
                lens.GetHorizontalApertureOffsetAttr().Set(
                    focal * (width / 2 - intrinsic["cx"]) / intrinsic["fx"]
                )
                lens.GetVerticalApertureOffsetAttr().Set(
                    focal * (intrinsic["cy"] - height / 2) / intrinsic["fy"]
                )

    def _configure_drives(self):
        if self.robot.num_dof != 6:
            raise RuntimeError(f"Expected six SO-101 DOFs, found {self.robot.num_dof}")
        kps, kds = np.empty(6), np.empty(6)
        kps[self.indices] = self.cfg["robot"]["stiffness"]
        kds[self.indices] = self.cfg["robot"]["damping"]
        self.robot.get_articulation_controller().set_gains(
            kps=kps, kds=kds, save_to_usd=True
        )
        self.robot.get_articulation_controller().set_max_efforts(
            np.array(self.cfg["robot"]["effort_limit"]), joint_indices=self.indices
        )

    def reset(self, seed):
        if self.root != "/World":
            raise RuntimeError("Reset shared environments through ParallelEnvironments.")
        self.world.reset()
        self._reset_state(seed)
        for _ in range(self.cfg["physics_hz"]):
            self.world.step(render=False, update_fabric=True)
        self._capture()
        self._finish_reset()
        return self.observe()

    def _reset_state(self, seed):
        """Reset this scene's objects without advancing or resetting the world."""
        from isaacsim.core.utils.types import ArticulationAction
        from pxr import Gf

        self.tracker = None
        self._configure_drives()
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        from .layout import sample_layout

        xy, self.target_xy, swapped = sample_layout(self.cfg, rng, return_swapped=True)
        self.layout_variant = "swapped" if swapped else "default"
        self.target.set_world_pose(
            self.origin + np.r_[self.target_xy, self.support_z + 0.0001]
        )
        color_names = list(self.cube_color_variations)
        color_index = (self.seed - 10000) % len(color_names)
        color_name = (
            color_names[color_index]
            if self.cube_color_variation_enabled
            else self.cfg["cube"].get("default_color_name", color_names[0])
        )
        if color_name not in self.cube_color_variations:
            color_name = color_names[0]
        cube_color = self.cube_color_variations[color_name]
        light_range = self.visual_variation.get("light_intensity", [1000.0, 1000.0])
        light_intensity = (
            float(rng.uniform(light_range[0], light_range[1]))
            if self.lighting_variation_enabled
            else float(self.visual_variation.get("base_intensity", 1000.0))
        )
        light_intensity *= self.brightness_scale
        bg = self.visual_variation.get("background_color", {})
        gray = np.asarray(bg.get("gray", [0.58, 0.59, 0.60]), dtype=float)
        gray_beige = np.asarray(
            bg.get("gray_beige", [0.68, 0.64, 0.57]), dtype=float
        )
        jitter = float(bg.get("jitter", 0.0))
        background_color = np.clip(
            gray
            + (rng.uniform() if self.lighting_variation_enabled else 0.0)
            * (gray_beige - gray)
            + (
                rng.uniform(-jitter, jitter, 3)
                if self.lighting_variation_enabled
                else 0.0
            ),
            0.0,
            1.0,
        )
        light_color_cfg = self.visual_variation.get("light_color", {})
        base_light_color = np.asarray(
            light_color_cfg.get("base", [0.72, 0.76, 0.82]), dtype=float
        )
        varied_light_color = np.asarray(
            light_color_cfg.get("variation_to", base_light_color), dtype=float
        )
        light_color = (
            base_light_color
            + rng.uniform() * (varied_light_color - base_light_color)
            if self.lighting_variation_enabled
            else base_light_color
        )
        self.cube.get_applied_visual_material().set_color(
            np.asarray(cube_color, dtype=float)
        )
        self.background_light.GetIntensityAttr().Set(
            float(self.visual_variation.get("background_intensity", 250.0)) * self.brightness_scale
        )
        self.background_light.GetColorAttr().Set(
            Gf.Vec3f(*background_color.tolist())
        )
        self.key_light.GetIntensityAttr().Set(light_intensity)
        self.key_light.GetColorAttr().Set(Gf.Vec3f(*light_color.tolist()))
        self.task = (
            f"Pick up the {color_name} cube and place it on the "
            f"{self.cfg['target'].get('task_label', 'target')}."
            if self.cube_color_variation_enabled
            else self.cfg["task"]
        )
        self.variation = {
            "cube_color_name": color_name,
            "cube_color_rgb": list(cube_color),
            "light_intensity": light_intensity,
            "light_color_rgb": light_color.tolist(),
            "background_color_rgb": background_color.tolist(),
        }
        home = np.array(self.cfg["robot"]["home_rad"], dtype=np.float32)
        self.robot.set_joint_positions(home, joint_indices=self.indices)
        self.robot.set_joint_velocities(np.zeros(6), joint_indices=self.indices)
        self.robot.apply_action(
            ArticulationAction(joint_positions=home, joint_indices=self.indices)
        )
        self.last_action = home.copy()
        self.cube.set_world_pose(
            self.origin + np.r_[xy, self.support_z + self.cfg["cube"]["size"] / 2],
            np.array([1.0, 0, 0, 0]),
        )
        self.cube.set_linear_velocity(np.zeros(3))
        self.cube.set_angular_velocity(np.zeros(3))
        self.spawn_xy = xy.copy()

    def _finish_reset(self):
        base_position, base_quat = self.robot.get_world_pose()
        expected_rotation = Rotation.from_euler(
            "z", self.cfg["robot"].get("base_yaw_rad", 0.0)
        )
        actual_rotation = Rotation.from_quat(np.asarray(base_quat)[[1, 2, 3, 0]])
        if (
            np.linalg.norm(base_position - self.origin - self.cfg["robot"]["base_position"]) > 0.002
            or (expected_rotation.inv() * actual_rotation).magnitude() > 0.002
        ):
            raise RuntimeError("Physical robot base pose does not match IK configuration.")
        self.initial_position = self.cube.get_world_pose()[0].copy() - self.origin
        if np.linalg.norm(self.initial_position[:2] - self.spawn_xy) > 0.002:
            raise RuntimeError(
                "Cube moved during reset settling; inspect the home pose."
            )
        self.tracker = SuccessTracker(
            float(self.initial_position[2]),
            tuple(self.target_xy),
            self.support_z,
            self.cfg["cube"]["size"],
            tuple(self.cfg["target"]["size"]),
        )
        self.ticks, self.clipped_actions = 0, 0

    def project_camera_points(self, name, points):
        """Project through the calibrated, undistorted camera, including its centre."""
        intrinsic = self.cfg["cameras"][name].get("intrinsic")
        camera = self.cameras[name]
        if intrinsic is None:
            return camera.get_image_coords_from_world_points(np.asarray(points) + self.origin)
        position, quaternion = camera.get_world_pose(camera_axes="usd")
        rotation = Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).as_matrix()
        local = (np.asarray(points) + self.origin - position) @ rotation
        # USD looks down -Z with +Y up; OpenCV looks down +Z with +Y down.
        local *= [1, -1, -1]
        return local[:, :2] / local[:, 2:] * [intrinsic["fx"], intrinsic["fy"]] + [
            intrinsic["cx"], intrinsic["cy"]
        ]

    def observe(self):
        images = {}
        for name, cam in self.cameras.items():
            width, height = self.cfg["cameras"][name].get(
                "resolution", self.cfg["cameras"]["resolution"]
            )
            rgba = cam.get_rgba()
            if rgba is None or rgba.shape != (height, width, 4):
                raise RuntimeError(f"Camera {name} did not produce an RGBA frame.")
            images[name] = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
        return {
            "images": images,
            "state": self.robot.get_joint_positions(joint_indices=self.indices).astype(
                np.float32
            ),
            "task": self.task,
        }

    def _capture(self, check_time=False):
        import carb
        import omni.replicator.core as rep

        # Synchronous RGB capture without advancing unaccounted physics time.
        before = self.world.current_time
        self.world.render()  # Flush the most recent physics poses to Fabric.
        settings = carb.settings.get_settings()
        enabled = settings.get("/app/player/playSimulations")
        settings.set("/app/player/playSimulations", False)
        try:
            # Warm materials after reset; assets stay unchanged within episodes.
            rep.orchestrator.step(
                rt_subframes=1 if check_time else 4,
                delta_time=0.0,
                pause_timeline=False,
            )
        finally:
            settings.set("/app/player/playSimulations", enabled)
        if check_time and abs(self.world.current_time - before) > 1e-7:
            raise RuntimeError("Camera capture advanced unrecorded physics time.")

    def privileged_state(self):
        position, quat = self.cube.get_world_pose()
        force = np.asarray(
            self.contacts.get_contact_force_matrix(dt=1 / self.cfg["physics_hz"])
        )
        touches = (np.linalg.norm(force.reshape(2, 3), axis=1) > 1e-4).tolist()
        return {
            "position": position - self.origin,
            "rotation": Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix(),
            "linear_velocity": self.cube.get_linear_velocity(),
            "angular_velocity": self.cube.get_angular_velocity(),
            "finger_contacts": touches,
            "gripper_open": bool(
                self.robot.get_joint_positions(joint_indices=self.indices)[5] > 0.6
            ),
        }

    def _apply_action(self, joint_targets):
        from isaacsim.core.utils.types import ArticulationAction

        if self.tracker is None or self.done:
            raise RuntimeError("Reset the environment before stepping a new episode.")
        action = np.asarray(joint_targets, dtype=np.float32)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError(
                "Action must contain six finite absolute joint targets in radians."
            )
        delta = self.cfg["robot"]["max_speed_rad_s"] / self.cfg["control_hz"]
        action_safe = np.clip(
            np.clip(action, self.ik.lower, self.ik.upper),
            self.last_action - delta,
            self.last_action + delta,
        ).astype(np.float32)
        self.clipped_actions += int(not np.allclose(action, action_safe, atol=1e-6))
        self.last_action = action_safe.copy()
        self.robot.apply_action(
            ArticulationAction(joint_positions=action_safe, joint_indices=self.indices)
        )
        self.last_samples = []

    def _physics_step(self):
        before = self.world.current_time
        self.world.step(render=False, update_fabric=True)
        if abs(self.world.current_time - before - 1 / self.cfg["physics_hz"]) > 1e-7:
            raise RuntimeError("Actual simulator time step differs from the protocol.")

    def _record_sample(self):
        self.ticks += 1
        sample = self.privileged_state()
        self.tracker.update(**sample, dt=1 / self.cfg["physics_hz"])
        self.last_samples.append(
            {
                **{
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in sample.items()
                },
                "tick": self.ticks,
                "success": bool(self.tracker.success),
            }
        )

    def step(self, joint_targets):
        self._apply_action(joint_targets)
        for _ in range(self.cfg["physics_hz"] // self.cfg["control_hz"]):
            self._physics_step()
            self._record_sample()
        self._capture(check_time=True)
        return self.observe(), self.done

    @property
    def done(self):
        return self.tracker.success or self.ticks >= round(
            PROTOCOL["time_limit_s"] * self.cfg["physics_hz"]
        )

    def result(self):
        return {
            **self.tracker.result(),
            "seed": self.seed,
            "task": self.task,
            "visual_variation": self.variation,
            "sim_time_s": self.ticks / self.cfg["physics_hz"],
            "initial_position": self.initial_position.tolist(),
            "target_center_xy": self.target_xy.tolist(),
            "layout_variant": self.layout_variant,
            "clipped_actions": self.clipped_actions,
        }

    def close(self):
        if self.owns_world:
            self.world.stop()
            self.world.clear_instance()
