"""MoT PD Clean synchronous inference on the shared dual-head runtime."""

from wall_x.embodiments import get_embodiment
from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.dual_head.selfcheck import run_selfcheck as check_reference
from wall_x.inference.routing import is_mot2612_checkpoint
from wall_x.robot_types import TELETWIN, internal_robot_type

from . import form2, protocol
from .bundle import MODEL_ID, identity, model_directory


class _ArmContext(DualHeadEngine):
    """Independent desktop prompt and processor, sharing the Quanta model and lock."""

    model_id = MODEL_ID


class MoT2612Engine(DualHeadEngine):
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
    ):
        if accelerate not in ("none", "cached", "cuda_graph"):
            raise ValueError("Unknown acceleration mode")
        self.accelerate = accelerate
        form2.check_mode(robot_type, control_mode)
        self.control_mode = control_mode
        form2.wire_rows(response_profile)
        self.response_profile = response_profile
        self.robot_type = internal_robot_type(robot_type)
        checkpoint_path = model_directory(checkpoint_path)
        if not is_mot2612_checkpoint(checkpoint_path):
            raise ValueError("Expected a complete WALL-OSS-1.0 directory")
        self.package_identity = identity(checkpoint_path)
        self.model_id = self.package_identity["model_id"]
        super().__init__(
            checkpoint_path,
            device,
            robot_id,
            num_inference_timesteps=num_inference_timesteps,
        )
        if accelerate != "none":
            from wall_x.model.physical_dynamics.cached import ActionDecoder

            self.wrapper.model._pd_decoder = ActionDecoder(accelerate == "cuda_graph")
        if self.profile.body != "none" and self.control_mode != "full_body":
            self._arms = _ArmContext(
                checkpoint_path,
                device,
                shared_engine=self,
                num_inference_timesteps=self.nfe,
            )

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
        }

    def standard_response(self, request):
        with protocol.validate(
            "invalid_request", "Invalid Form 2 request or unsupported fields"
        ):
            body = form2.needs_body(request, self.robot_type, self.control_mode)
            context = self._arms if self.profile.body != "none" and not body else self
            obs = form2.to_internal(
                request,
                context.robot,
                robot_type=context.robot_type,
                horizon=self.horizon,
                nfe=self.nfe,
            )
            form2.decode_views(obs)
        return form2.response(
            request["embodiment"],
            DualHeadEngine.infer(context, obs),
            robot_type=context.robot_type,
            horizon=self.horizon,
            return_body=request.get("return_body"),
        )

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
