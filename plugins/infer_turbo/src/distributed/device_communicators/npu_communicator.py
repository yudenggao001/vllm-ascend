# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger

from infer_turbo.distributed.device_communicators.quant_allreduce import MIN_NUMEL, TP_SIZE, quantized_tp2_sum_
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.distributed.device_communicators.npu_communicator import NPUCommunicator

logger = init_logger(__name__)


class TurboNPUCommunicator(NPUCommunicator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = get_current_vllm_config_or_none()
        self.use_quantized_tp2 = (
            self.unique_name.partition(":")[0] == "tp"
            and self.world_size == TP_SIZE
            and config is not None
            and config.model_config is not None
            and config.model_config.enforce_eager
            and config.additional_config.get("infer_turbo_quant_allreduce", True) is True
            and get_ascend_device_type() == AscendDeviceType.A2
        )
        self.reported_quantized_call = False

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if (
            self.use_quantized_tp2
            and input_.device.type == "npu"
            and input_.dtype == torch.bfloat16
            and input_.ndim >= 2
            and input_.numel() >= MIN_NUMEL
        ):
            if not self.reported_quantized_call:
                logger.info("infer_turbo TP INT8 path selected: group=%s rank=%s", self.unique_name, self.rank_in_group)
                self.reported_quantized_call = True
            return quantized_tp2_sum_(input_, self.device_group)
        return super().all_reduce(input_)
