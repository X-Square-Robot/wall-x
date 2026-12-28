"""MoT PD Clean synchronous inference on the shared dual-head runtime."""

from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.dual_head.selfcheck import run_selfcheck as check_reference
from wall_x.inference.routing import is_mot2612_checkpoint
from wall_x.robot_types import TELETWIN, internal_robot_type

from . import form2, protocol
from .bundle import MANIFEST_SHA256, MODEL_ID, identity, model_directory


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
    ):
        form2.check_mode(robot_type, control_mode)
        self.control_mode = control_mode
        form2.wire_rows(response_profile)
        self.response_profile = response_profile
        self.robot_type = internal_robot_type(robot_type)
        checkpoint_path = model_directory(checkpoint_path)
        if not is_mot2612_checkpoint(checkpoint_path):
            raise ValueError("Expected a complete WALL-OSS-1.0 directory")
        self.package_identity = identity(checkpoint_path)
        super().__init__(checkpoint_path, device, robot_id)
        if self.robot_type == "ex001" and self.control_mode != "full_body":
            self._arms = _ArmContext(checkpoint_path, device, shared_engine=self)

    @property
    def metadata(self):
        return {
            **super().metadata,
            "control_mode": self.control_mode,
            **form2.metadata(self.robot_type, self.response_profile),
            **getattr(self, "package_identity", {}),
        }

    def standard_response(self, request):
        with protocol.validate(
            "invalid_request", "Invalid Form 2 request or unsupported fields"
        ):
            body = form2.needs_body(request, self.robot_type, self.control_mode)
            context = self._arms if self.robot_type == "ex001" and not body else self
            obs = form2.to_internal(
                request, context.robot, robot_type=context.robot_type
            )
            form2.decode_views(obs)
        return form2.response(
            request["embodiment"],
            DualHeadEngine.infer(context, obs),
            robot_type=context.robot_type,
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
                return form2.profiled_reply(standard, self.response_profile)
        if self.robot_type == "ex001":
            raise ValueError("quanta_x1_pro expects public_v2 Form 2 observations")
        return super().infer(request)


def run_selfcheck(engine, fixture_path):
    return check_reference(
        engine,
        fixture_path,
        model_id=MODEL_ID,
        bundle_sha256=getattr(engine, "package_identity", {}).get(
            "manifest_sha256", MANIFEST_SHA256
        ),
    )
