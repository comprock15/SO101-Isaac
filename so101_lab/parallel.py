"""Two independent pick-and-place scenes advanced by one Isaac Sim world."""

from .environment import Environment


class ParallelEnvironments:
    num_envs = 2

    def __init__(self, cfg, data_dir):
        from pxr import Sdf, UsdPhysics

        self.cfg = cfg
        self.environments = []
        self.origins = [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]
        try:
            for index, origin in enumerate(self.origins):
                first = self.environments[0] if self.environments else None
                self.environments.append(Environment(
                    cfg, data_dir,
                    world=first.world if first is not None else None,
                    root=f"/World/env_{index}", origin=origin,
                    defer_initialize=True,
                    shared_lights=(first.background_light, first.key_light)
                    if first is not None else None,
                ))
            self.world = self.environments[0].world
            # Separate roots, collision groups and >camera-far-plane spacing
            # keep each robot, its contacts and camera views in its own scene.
            groups = []
            for env in self.environments:
                group = UsdPhysics.CollisionGroup.Define(
                    self.world.stage, f"{env.root}/collision_group"
                )
                collection = group.GetCollidersCollectionAPI()
                collection.CreateExpansionRuleAttr().Set("expandPrims")
                collection.CreateIncludesRel().SetTargets([Sdf.Path(env.root)])
                groups.append(group)
            for index, group in enumerate(groups):
                group.CreateFilteredGroupsRel().SetTargets([
                    other.GetPrim().GetPath()
                    for i, other in enumerate(groups) if i != index
                ])
            self.world.reset()
            for env in self.environments:
                env.initialize()
        except BaseException:
            if self.environments:
                self.environments[0].close()
            raise

    def reset(self, seeds):
        """Start a batch; reset/settling never advances another recorded episode."""
        from pxr import Gf

        if not 1 <= len(seeds) <= self.num_envs:
            raise ValueError("A parallel batch needs one or two seeds.")
        self.world.reset()
        for index, env in enumerate(self.environments):
            env.cube_color_variation_enabled = False
            env.lighting_variation_enabled = True
            env._reset_state(seeds[index] if index < len(seeds) else seeds[0])
        # A dome is global. Share both lights rather than doubling illumination.
        # Both recordings report the actual lighting selected by the first seed.
        first = self.environments[0]
        lighting_keys = ("light_intensity", "light_color_rgb", "background_color_rgb")
        first.key_light.GetIntensityAttr().Set(first.variation["light_intensity"])
        first.key_light.GetColorAttr().Set(Gf.Vec3f(*first.variation["light_color_rgb"]))
        first.background_light.GetColorAttr().Set(
            Gf.Vec3f(*first.variation["background_color_rgb"])
        )
        for env in self.environments:
            env.variation.update({key: first.variation[key] for key in lighting_keys})
            env.variation["lighting_seed"] = int(seeds[0])
        for _ in range(self.cfg["physics_hz"]):
            self.world.step(render=False, update_fabric=True)
        first._capture()
        for env in self.environments:
            env._finish_reset()
        return [env.observe() for env in self.environments[:len(seeds)]]

    def step(self, actions):
        if not 1 <= len(actions) <= self.num_envs:
            raise ValueError("Expected one action slot per episode in this batch.")
        active = [index for index, action in enumerate(actions) if action is not None]
        if not active:
            raise ValueError("There are no active episodes to advance.")
        for index in active:
            self.environments[index]._apply_action(actions[index])
        for _ in range(self.cfg["physics_hz"] // self.cfg["control_hz"]):
            self.environments[0]._physics_step()
            for index in active:
                self.environments[index]._record_sample()
        # A single render/capture updates all four camera products together.
        self.environments[0]._capture(check_time=True)
        return [
            (env.observe(), env.done) if index in active else (None, True)
            for index, env in enumerate(self.environments[:len(actions)])
        ]

    def close(self):
        self.environments[0].close()


def collect_parallel(pool, cfg, seeds, output):
    """Yield archives in seed order; completed slots wait for their batch mate."""
    import traceback

    from .expert import Expert
    from .recording import EpisodeWriter

    def error(seed, exc):
        return {
            "seed": seed, "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    for start in range(0, len(seeds), pool.num_envs):
        batch = seeds[start:start + pool.num_envs]
        jobs = [
            {"writer": EpisodeWriter(output / "pending", seed, cfg), "result": None}
            for seed in batch
        ]
        try:
            observations = pool.reset(batch)
            for index, job in enumerate(jobs):
                env = pool.environments[index]
                job["policy"] = Expert(env.ik, cfg)
                job["policy"].reset(
                    env.initial_position, observations[index]["state"], env.target_xy
                )
                job["observation"] = observations[index]
        except Exception as exc:
            for seed, job in zip(batch, jobs):
                job["result"] = error(seed, exc)
        while any(job["result"] is None for job in jobs):
            actions = []
            for seed, job in zip(batch, jobs):
                action = None
                if job["result"] is None:
                    try:
                        action = job["policy"].action(job["observation"])
                    except Exception as exc:
                        job["result"] = error(seed, exc)
                actions.append(action)
            if all(action is None for action in actions):
                break
            try:
                transitions = pool.step(actions)
            except Exception as exc:
                for seed, job in zip(batch, jobs):
                    if job["result"] is None:
                        job["result"] = error(seed, exc)
                break
            for index, (job, action) in enumerate(zip(jobs, actions)):
                if action is None:
                    continue
                env = pool.environments[index]
                observation, done = transitions[index]
                try:
                    job["writer"].add(
                        job["observation"], env.last_action, done, env.last_samples
                    )
                    job["observation"] = observation
                    if done:
                        job["result"] = env.result()
                except Exception as exc:
                    job["result"] = error(batch[index], exc)
        for index, job in enumerate(jobs):
            if job["result"] is None:
                raise RuntimeError("Parallel episode ended without a result.")
            job["result"]["environment_index"] = index
            yield job["writer"], job["result"]
