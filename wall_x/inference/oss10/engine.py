"""Task B inference with optional session-scoped physical prefixes."""

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.dual_head.selfcheck import run_selfcheck as check_reference
from wall_x.inference.routing import is_oss10_checkpoint
from wall_x.robot_types import TELETWIN, internal_robot_type

from . import form2, protocol, rtc
from .bundle import MODEL_ID, identity, model_directory


class _SharedContext(DualHeadEngine):
    """Independent desktop prompt and processor, sharing the Quanta model and lock."""

    model_id = MODEL_ID

    def __init__(self, *args, robot_type="desktop", **kwargs):
        self.robot_type = robot_type
        super().__init__(*args, **kwargs)


def supported_profiles(wrapper, mobile):
    """Require both tensor normalizers and explicit S/R statistics for each tool."""
    from wall_x.inference.dual_head._reference.infer.model_wrapper import (
        _normalizer_key_set,
    )

    if not hasattr(wrapper, "pd"):
        return ()
    keys = _normalizer_key_set(wrapper.normalizer_action) & _normalizer_key_set(
        wrapper.normalizer_propri
    )
    hook = wrapper.pd.hook
    result = []
    for name in form2.PUBLIC_PROFILES:
        profile = get_embodiment(name)
        family, tool = profile.scope
        if mobile and profile.body == "none":
            continue
        if "/".join(profile.scope) not in keys:
            continue
        if not all(
            tool in (table or {}).get(family, {})
            for table in (hook._stats, hook._m_stats)
        ):
            continue
        if hook.normalizer_for(family, tool) is not None:
            result.append(name)
    return tuple(result)


class OSS10Engine(DualHeadEngine):
    plans = None
    trained_delay = 0
    control_mode = "auto"
    model_id = MODEL_ID
    response_profile = "x2robot_sync"

    def __init__(
        self,
        checkpoint_path,
        device="cuda:0",
        robot_id=None,
        robot_type=TELETWIN,
        response_profile="x2robot_sync",
        control_mode="auto",
        num_inference_timesteps=10,
        accelerate="none",
        enable_rtc=False,
        max_inference_delay=4,
    ):
        if (
            not isinstance(enable_rtc, bool)
            or isinstance(max_inference_delay, bool)
            or not isinstance(max_inference_delay, int)
            or not 1 <= max_inference_delay <= 6
        ):
            raise ValueError(
                "Expected boolean enable_rtc and max_inference_delay in 1..6"
            )
        if accelerate not in ("none", "cached", "cuda_graph"):
            raise ValueError("Unknown acceleration mode")
        if internal_robot_type(robot_type) == "libero_panda":
            raise ValueError(
                "LIBERO requires WallOSSPolicy or scripts/eval_libero_oss10.py, not the robot WebSocket service"
            )
        self.accelerate = accelerate
        form2.check_mode(robot_type, control_mode)
        self.control_mode = control_mode
        form2.wire_rows(response_profile)
        self.response_profile = response_profile
        self.robot_type = internal_robot_type(robot_type)
        checkpoint_path = model_directory(checkpoint_path)
        if not is_oss10_checkpoint(checkpoint_path):
            raise ValueError("Expected a complete WALL-OSS-1.0 directory")
        self.package_identity = identity(checkpoint_path)
        self.model_id = self.package_identity["model_id"]
        super().__init__(
            checkpoint_path,
            device,
            robot_id,
            num_inference_timesteps=num_inference_timesteps,
        )
        if getattr(self, "pd_config", None) is not None:
            self.trained_delay = rtc.trained_limit(
                self.package_identity, self.pd_config, self.horizon
            )
        if enable_rtc:
            if max_inference_delay > self.trained_delay:
                raise ValueError(
                    f"RTC delay exceeds checkpoint support ({self.trained_delay})"
                )
            self.plans = rtc.Plans(max_inference_delay)
        if accelerate != "none":
            from wall_x.model.physical_dynamics.cached import ActionDecoder

            self.wrapper.model._pd_decoder = ActionDecoder(accelerate == "cuda_graph")
        if self.profile.body != "none" and self.control_mode != "full_body":
            self._arms = _SharedContext(
                checkpoint_path,
                device,
                shared_engine=self,
                num_inference_timesteps=self.nfe,
            )

        self._supported = supported_profiles(self.wrapper, self.profile.body != "none")
        self.contexts = {}
        self._checkpoint = checkpoint_path
        self._device = device

    @property
    def supported(self):
        if hasattr(self, "_supported"):
            return self._supported
        return (
            (form2.QUANTA_GRIPPER,)
            if self.profile.body != "none"
            else form2.EMBODIMENTS
        )

    def _context(self, profile, body):
        primary = self._arms if self.profile.body != "none" and not body else self
        if profile.scope == self.profile.scope:
            return primary
        key = (profile.scope, body)
        if key not in self.contexts:
            ctx = _SharedContext(
                self._checkpoint,
                self._device,
                robot_type=primary.robot_type,
                shared_engine=self,
                embodiment_profile=profile,
                num_inference_timesteps=self.nfe,
            )
            self.contexts[key] = ctx
        return self.contexts[key]

    @property
    def profile(self):
        return get_embodiment(self.robot_type)

    @property
    def metadata(self):
        return {
            **super().metadata,
            "accelerate": getattr(self, "accelerate", "none"),
            "control_mode": self.control_mode,
            **form2.metadata(
                self.robot_type,
                self.response_profile,
                horizon=self.horizon,
                package=getattr(self, "package_identity", None),
            ),
            "embodiments": sorted(
                self.supported, key=lambda name: name != self.profile.name
            ),
            "grippers": {
                name: dict(
                    unit=p.gripper_unit,
                    validation=list(p.gripper_range),
                    nominal=p.nominal_gripper_range,
                )
                for name in self.supported
                for p in (get_embodiment(name),)
            },
            "rtc_enabled": self.plans is not None,
            "max_inference_delay": self.plans.limit if self.plans else 0,
            "trained_max_inference_delay": self.trained_delay,
            "prefix_conditioning": "full_row_pin" if self.plans else "none",
            "effective_delay": 0,
        }

    def reset(self):
        with self._lock:
            if self.plans:
                self.plans.entries.clear()

    def standard_response(self, request):
        with self._lock:
            return self._standard_response(request.copy())

    def _standard_response(self, request):
        with protocol.validate(
            "invalid_request", "Invalid Form 2 request or unsupported fields"
        ):
            body = form2.needs_body(request, self.robot_type, self.control_mode)
            profile = form2.requested_profile(request.get("embodiment"))
            if profile.name not in self.supported:
                raise protocol.RequestError(
                    "unsupported_embodiment",
                    "No matching normalization scope in this checkpoint",
                )
        # Lazy context construction is server work, not a request conversion.
        context = self._context(profile, body)
        with protocol.validate(
            "invalid_request", "Invalid Form 2 request or unsupported fields"
        ):
            scope = (profile.name, body, request.get("instruction"))
            prefix = self.plans.begin(request, scope) if self.plans else None
            sid = request.get("session_id") if self.plans else None
            obs = form2.to_internal(
                request,
                context.robot,
                robot_type=context.robot_type,
                horizon=self.horizon,
                nfe=self.nfe,
                supported=self.supported,
            )
            form2.decode_views(obs)
        opts = dict(prefix=prefix, return_plan=True) if sid else {}
        output = DualHeadEngine.infer(context, obs, **opts)
        reply = form2.response(
            request["embodiment"],
            output,
            robot_type=context.robot_type,
            horizon=self.horizon,
            return_body=request.get("return_body"),
        )

        if prefix is not None:
            for key, rows in prefix.body.items():
                if key in reply["actions"]:
                    reply["actions"][key][: prefix.delay] = rows.tolist()
        reply["rtc"].update(
            enabled=prefix is not None,
            rtc_enabled=self.plans is not None,
            trained_max_delay=self.trained_delay,
            trained_max_inference_delay=self.trained_delay,
            max_inference_delay=self.plans.limit if self.plans else 0,
            effective_delay=prefix.delay if prefix else 0,
            prefix_conditioning="full_row_pin" if prefix else "none",
        )
        if sid:
            self.plans.save(sid, scope, obs["state"], output["_follow"], reply, prefix)
        return reply

    def infer(self, request):
        if protocol.public_request(request):
            with self._lock:
                standard = self.standard_response(request)
                if self.control_mode == "arms_only":
                    standard["actions"] = {
                        key: standard["actions"][key] for key in form2.ARMS
                    }
                return form2.profiled_reply(
                    standard, self.response_profile, self.horizon
                )
        if self.profile.body != "none":
            raise ValueError("quanta_x1_pro expects public_v2 Form 2 observations")
        return super().infer(request)


def run_selfcheck(engine, fixture_path):
    return check_reference(
        engine,
        fixture_path,
        model_id=engine.model_id,
        bundle_sha256=engine.package_identity["manifest_sha256"],
    )
