"""MoT PD Clean synchronous inference on the shared dual-head runtime."""

from wall_x.inference.dual_head.engine import DualHeadEngine
from wall_x.inference.dual_head.selfcheck import run_selfcheck as check_reference
from wall_x.inference.routing import is_mot2612_checkpoint

from . import form2
from .bundle import MANIFEST_SHA256, MODEL_ID, identity, model_directory


class MoT2612Engine(DualHeadEngine):
    model_id = MODEL_ID

    def __init__(
        self, checkpoint_path, device="cuda:0", robot_id=None, robot_type="desktop"
    ):
        if robot_type not in ("desktop", "ex001"):
            raise ValueError("Expected a desktop or ex001 service")
        self.robot_type = robot_type
        checkpoint_path = model_directory(checkpoint_path)
        if not is_mot2612_checkpoint(checkpoint_path):
            raise ValueError("Expected a complete WALL-OSS-1.0 directory")
        self.package_identity = identity(checkpoint_path)
        super().__init__(checkpoint_path, device, robot_id)

    @property
    def metadata(self):
        return {
            **super().metadata,
            **form2.metadata(self.robot_type),
            **getattr(self, "package_identity", {}),
        }

    def infer(self, request):
        if isinstance(request, dict) and (
            "observation" in request
            or "embodiment" in request
            or request.get("api_schema") == "public_v2"
        ):
            obs = form2.to_internal(request, self.robot, robot_type=self.robot_type)
            return form2.response(
                request["embodiment"],
                super().infer(obs),
                robot_type=self.robot_type,
                return_body=request.get("return_body"),
            )
        if self.robot_type == "ex001":
            raise ValueError("EX001 expects public_v2 Form 2 full-body observations")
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
