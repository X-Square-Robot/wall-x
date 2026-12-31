# Wall-X adaptation of the Qwen3.5 implementation for WALL-OSS-1.0.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os

from transformers.configuration_utils import PreTrainedConfig, layer_type_validation
from transformers.modeling_rope_utils import RopeParameters


class VLAConfig(PreTrainedConfig):
    r"""
    A unified configuration class for VLA (Vision-Language-Action) specific parameters.
    This class centralizes all action-related, state-related, and flow-matching parameters
    that extend a VLM into a VLA model.

    Args:
        action_hidden_size (`int`, *optional*, defaults to 2048):
            Hidden dimension for the action head / action expert MLP.
        state_hidden_size (`int`, *optional*, defaults to 2048):
            Hidden dimension for the state encoder MLP.
        num_experts (`int`, *optional*, defaults to 4):
            Number of MoE experts used in the action/state mixture-of-experts layers.
        experts (`list`, *optional*):
            Expert configuration list. Each element describes one expert's architecture.
        dof_config (`dict`, *optional*):
            Degrees-of-freedom configuration describing the robot's action space
            (e.g. joint dimensions, gripper dims, etc.).
        noise_scheduler (`dict`, *optional*):
            Configuration for the diffusion / flow-matching noise scheduler
            (e.g. num_train_timesteps, beta_schedule).
        dim_inputs (`tuple[int, int]`, *optional*, defaults to `(1536, 1536)`):
            Input projection dimensions for the (state, action) tokens respectively.
        attention_moe (`bool`, *optional*, defaults to `False`):
            Whether to apply MoE routing on the attention module.
        mlp_moe (`bool`, *optional*, defaults to `False`):
            Whether to apply MoE routing on the MLP module.
        norm_moe (`bool`, *optional*, defaults to `False`):
            Whether to apply MoE routing on the normalization layers.
        mot_opt (`bool`, *optional*, defaults to `False`):
            Whether to enable Mixture-of-Tokens optimization.
        ar_loss_weight (`float`, *optional*, defaults to 1.0):
            Weight of the auto-regressive language modelling loss during joint training.
        use_state_string_representation (`bool`, *optional*, defaults to `False`):
            Whether to encode robot states as string tokens instead of continuous embeddings.
        use_adarms (`bool`, *optional*, defaults to `False`):
            Whether to use AdaRMS conditioning (adaptive RMS-norm conditioned on a context vector).
        proj_with_mask (`bool`, *optional*, defaults to `True`):
            Whether to apply a binary mask when projecting action tokens into the LLM space.
        adarms_cond_dim (`int`, *optional*):
            Dimension of the conditioning vector fed into AdaRMS layers.
            Defaults to `action_hidden_size` when `None`.
        action_horizon_flow (`int`, *optional*, defaults to 32):
            Number of flow-matching denoising steps used during action inference.
        causal_action_attention_mask (`bool`, *optional*, defaults to `False`):
            Whether to apply a causal mask over action token self-attention.
        use_flow_action_expert (`bool`, *optional*, defaults to `True`):
            Whether to use the dedicated flow-matching action expert head.
        use_x_pred (`bool`, *optional*, defaults to `False`):
            Whether to predict the clean sample x0 directly instead of the velocity/noise.
        attn_deterministic (`bool`, *optional*, defaults to `False`):
            Whether to force deterministic (non-Flash) attention for reproducibility.
        use_x_loss (`bool`, *optional*, defaults to `False`):
            Whether to add an auxiliary x0-prediction loss during flow-matching training.

    Example::

        >>> from wall_x.model.qact.qwen3_5.configuration_qwen3_5 import VLAConfig
        >>> vla_cfg = VLAConfig(action_hidden_size=1024, dof_config={"arm": 7, "gripper": 1})
    """

    model_type = "vla_config"

    def __init__(
        self,
        action_hidden_size: int = 2048,
        state_hidden_size: int = 2048,
        num_experts: int = 4,
        experts=None,
        dof_config=None,
        agent_pos_config=None,
        noise_scheduler=None,
        dim_inputs: tuple = (1536, 1536),
        action_mlp_intermediate_size: int = 1536,
        mlp_moe: bool = False,
        norm_moe: bool = False,
        use_mot: bool = False,
        mot_opt: bool = False,
        ar_loss_weight: float = 1.0,
        use_state_string_representation: bool = False,
        use_adarms: bool = True,
        proj_with_mask: bool = True,
        adarms_cond_dim=None,
        action_horizon_flow: int = 32,
        causal_action_attention_mask: bool = True,
        use_flow_action_expert: bool = True,
        use_x_pred: bool = False,
        attn_deterministic: bool = False,
        use_x_loss: bool = False,
        action_linear_attention: bool = True,
        num_flow_samples: int = 1,
        action_interleave_enabled: bool = False,
        rtc_train=None,
        use_per_token_tau: bool = False,
        rtc_rope_gap: int = 0,
        physical_dynamics: dict | None = None,
        flow_loss_weight: float = 1.0,
        a2l_vqa_ce_weight: float = 1.0,
        enable_lang_grounding_monitor: bool = False,
        vlm_token_compaction: bool = True,
        **kwargs,
    ):
        legacy_cb = kwargs.pop("cerebellum", None)
        super().__init__(**kwargs)

        from wall_x.model.physical_dynamics.config import (
            normalize_physical_dynamics_mapping,
        )

        self.action_hidden_size = action_hidden_size
        self.state_hidden_size = state_hidden_size
        self.num_experts = num_experts
        self.experts = experts
        self.dof_config = dof_config
        self.agent_pos_config = agent_pos_config
        self.noise_scheduler = noise_scheduler
        self.dim_inputs = tuple(dim_inputs)
        self.action_mlp_intermediate_size = action_mlp_intermediate_size
        self.use_mot = use_mot
        self.mlp_moe = mlp_moe
        self.norm_moe = norm_moe
        self.mot_opt = mot_opt
        self.ar_loss_weight = ar_loss_weight
        self.use_state_string_representation = use_state_string_representation
        self.use_adarms = use_adarms
        self.proj_with_mask = proj_with_mask
        self.adarms_cond_dim = (
            adarms_cond_dim if adarms_cond_dim is not None else action_hidden_size
        )
        self.action_horizon_flow = action_horizon_flow
        self.causal_action_attention_mask = causal_action_attention_mask
        self.use_flow_action_expert = use_flow_action_expert
        self.use_x_pred = use_x_pred
        self.attn_deterministic = attn_deterministic
        self.use_x_loss = use_x_loss
        self.action_linear_attention = action_linear_attention
        self.num_flow_samples = num_flow_samples
        self.rtc_train = rtc_train
        self.use_per_token_tau = use_per_token_tau
        self.rtc_rope_gap = rtc_rope_gap
        self.flow_loss_weight = float(flow_loss_weight)
        self.a2l_vqa_ce_weight = float(a2l_vqa_ce_weight)
        self.enable_lang_grounding_monitor = bool(enable_lang_grounding_monitor)
        self.vlm_token_compaction = bool(vlm_token_compaction)
        self.physical_dynamics = normalize_physical_dynamics_mapping(
            physical_dynamics, legacy_cerebellum=legacy_cb
        )
        if action_interleave_enabled:
            raise NotImplementedError(
                "WALL-OSS-1.0 does not support action interleaving"
            )


class Qwen3_5TextConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Qwen3_5TextModel`]. It is used to instantiate a
    Qwen3_5 model according to the specified arguments, defining the model architecture.
    Instantiating a configuration with the defaults will yield a similar configuration to that of
    Qwen3.5-9B-Instruct [Qwen/Qwen3.5-9B-Instruct](https://huggingface.co/Qwen/Qwen3.5-9B-Instruct).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.


    Args:
        vocab_size (`int`, *optional*, defaults to 248320):
            Vocabulary size of the model. Defines the number of different tokens that can be represented by the
            `inputs_ids`.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer encoder.
        num_attention_heads (`int`, *optional*, defaults to 16):
            Number of attention heads for each attention layer in the Transformer encoder.
        num_key_value_heads (`int`, *optional*, defaults to 4):
            This is the number of key_value heads that should be used to implement Grouped Query Attention. If
            `num_key_value_heads=num_attention_heads`, the model will use Multi Head Attention (MHA), if
            `num_key_value_heads=1` the model will use Multi Query Attention (MQA) otherwise GQA is used. When
            converting a multi-head checkpoint to a GQA checkpoint, each group key and value head should be constructed
            by meanpooling all the original heads within that group. For more details checkout [this
            paper](https://arxiv.org/pdf/2305.13245.pdf). If it is not specified, will default to `32`.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the rms normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether or not the model should return the last key/values attentions (not used by all models). Only
            relevant if `config.is_decoder=True`.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.
        rope_parameters (`RopeParameters`, *optional*):
            Dictionary containing the configuration parameters for the RoPE embeddings. The dictionary should contain
            a value for `rope_theta` and optionally parameters used for scaling in case you want to use RoPE
            with longer `max_position_embeddings`.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, value and output projection layers during self-attention.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        head_dim (`int`, *optional*, defaults to 256):
            Projection weights dimension in multi-head attention.
        linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
            Kernel size of the convolution used in linear attention layers.
        linear_key_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each key head in linear attention.
        linear_value_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each value head in linear attention.
        linear_num_key_heads (`int`, *optional*, defaults to 16):
            Number of key heads used in linear attention layers.
        linear_num_value_heads (`int`, *optional*, defaults to 32):
            Number of value heads used in linear attention layers.
        layer_types (`list[str]`, *optional*):
            Types of each layer (attention or linear).
        vla_config (`Union[VLAConfig, dict]`, *optional*, defaults to `VLAConfig`):
            The config object or dictionary for VLA (Vision-Language-Action) specific parameters.
            Centralizes all action, state, flow-matching and MoE settings needed when extending
            the VLM into a VLA model.
        pad_token_id (`int`, *optional*):
            Padding token id.
        bos_token_id (`int`, *optional*):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*):
            End of stream token id.

    ```python
    >>> from transformers import Qwen3_5TextModel, Qwen3_5TextConfig

    >>> # Initializing a Qwen3.5 style configuration
    >>> configuration =  Qwen3_5TextConfig()

    >>> # Initializing a model from the Qwen3.5-9B style configuration
    >>> model = Qwen3_5TextModel(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "qwen3_5_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {"vla_config": VLAConfig}

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size=248320,
        hidden_size=4096,
        intermediate_size=12288,
        num_hidden_layers=32,
        num_attention_heads=16,
        num_key_value_heads=4,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        tie_word_embeddings=False,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
        attention_bias=False,
        attention_dropout=0.0,
        head_dim=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        layer_types=None,
        vla_config=None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        **kwargs,
    ):
        kwargs["ignore_keys_at_rope_validation"] = {
            "mrope_section",
            "mrope_interleaved",
        }
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.head_dim = head_dim
        self.rope_parameters = rope_parameters
        kwargs.setdefault("partial_rotary_factor", 0.25)  # assign default for BC

        self.layer_types = layer_types
        if self.layer_types is None:
            interval_pattern = kwargs.get("full_attention_interval", 4)
            self.layer_types = [
                (
                    "linear_attention"
                    if bool((i + 1) % interval_pattern)
                    else "full_attention"
                )
                for i in range(self.num_hidden_layers)
            ]
        layer_type_validation(self.layer_types, self.num_hidden_layers)

        # linear attention part
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads

        # VLA config
        if isinstance(vla_config, dict):
            self.vla_config = self.sub_configs["vla_config"](**vla_config)
        elif vla_config is None:
            self.vla_config = self.sub_configs["vla_config"]()
        else:
            self.vla_config = vla_config

        super().__init__(**kwargs)

    @property
    def causal_action_attention_mask(self):
        return self.vla_config.causal_action_attention_mask


class Qwen3_5VisionConfig(PreTrainedConfig):
    model_type = "qwen3_5"
    base_config_key = "vision_config"

    def __init__(
        self,
        depth=27,
        hidden_size=1152,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        num_heads=16,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=3584,
        num_position_embeddings=2304,
        initializer_range=0.02,
        _attn_implementation="flash_attention_2",  # Keep vision on FlashAttention.
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.initializer_range = initializer_range
        self._attn_implementation = _attn_implementation


class Qwen3_5Config(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`Qwen3_5Model`]. It is used to instantiate a
    Qwen3.5 model according to the specified arguments, defining the model architecture. Instantiating a configuration
    with the defaults will yield a similar configuration to that of
    Qwen3.5-9B-Instruct [Qwen/Qwen3.5-9B-Instruct](https://huggingface.co/Qwen/Qwen3.5-9B-Instruct).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.


    Args:
        text_config (`Union[PreTrainedConfig, dict]`, *optional*, defaults to `Qwen3_5TextConfig`):
            The config object or dictionary of the text backbone.
        vision_config (`Union[PreTrainedConfig, dict]`,  *optional*, defaults to `Qwen3_5VisionConfig`):
            The config object or dictionary of the vision backbone.
        vla_config (`Union[VLAConfig, dict]`, *optional*, defaults to `VLAConfig`):
            The config object or dictionary for VLA (Vision-Language-Action) specific parameters.
            This sub-config centralizes all action, state, flow-matching and MoE settings needed
            when extending the VLM into a VLA model. It is nested inside `text_config` and can be
            accessed via `config.text_config.vla_config`.
        image_token_id (`int`, *optional*, defaults to 248056):
            The image token index to encode the image prompt.
        video_token_id (`int`, *optional*, defaults to 248057):
            The video token index to encode the image prompt.
        vision_start_token_id (`int`, *optional*, defaults to 248053):
            The start token index to encode the image prompt.
        vision_end_token_id (`int`, *optional*, defaults to 248054):
            The end token index to encode the image prompt.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie the word embeddings.

    ```python
    >>> from wall_x.model.qact.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, VLAConfig

    >>> # Initializing a Qwen3.5 style configuration
    >>> configuration = Qwen3_5Config()

    >>> # Initializing a model with custom VLA parameters (nested inside text_config)
    >>> vla_cfg = VLAConfig(action_hidden_size=1024, dof_config={"arm": 7, "gripper": 1})
    >>> configuration = Qwen3_5Config(text_config={"vla_config": vla_cfg})

    >>> # Accessing the VLA configuration
    >>> configuration.text_config.vla_config.action_hidden_size
    ```"""

    model_type = "qwen3_5"
    sub_configs = {
        "vision_config": Qwen3_5VisionConfig,
        "text_config": Qwen3_5TextConfig,
        "vla_config": VLAConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        vla_config=None,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        tie_word_embeddings=False,
        _attn_implementation="flash_attention_2",
        **kwargs,
    ):
        self._skip_validation = (
            text_config is None and vision_config is None and vla_config is None
        )

        if isinstance(vla_config, dict):
            self.vla_config = self.sub_configs["vla_config"](**vla_config)
            if isinstance(text_config, dict):
                text_config.update({"vla_config": self.vla_config})
        elif vla_config is None:
            self.vla_config = self.sub_configs["vla_config"]()
        else:
            self.vla_config = vla_config

        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"]()
        else:
            self.text_config = text_config

        # Select by model type and preserve the vision attention backend.
        if isinstance(vision_config, dict):
            _vision_model_type = vision_config.get("model_type", "qwen3_5")
            if _vision_model_type == "qwen3_5_vla_vision":
                from wall_x.model.qact.qwen3_5.qwen3_5_vla_vision import (
                    Qwen3_5VLAVisionConfig,
                )

                self.vision_config = Qwen3_5VLAVisionConfig(**vision_config)
            elif _vision_model_type == "qwen3_5_dino_vision":
                raise ValueError("WALL-OSS-1.0 requires standard Qwen3.5 vision")
            else:
                self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        # Share the VLA configuration object with the text model.
        if hasattr(self.text_config, "vla_config"):
            self.vla_config = self.text_config.vla_config
        else:
            self.text_config.vla_config = self.vla_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs, _attn_implementation=_attn_implementation)
        self.attn_deterministic = getattr(self.vla_config, "attn_deterministic", False)
        self.text_config.attn_deterministic = self.attn_deterministic
        self.vision_config.attn_deterministic = self.attn_deterministic
        if hasattr(self.text_config, "vla_config"):
            self.text_config.vla_config.physical_dynamics = (
                self.vla_config.physical_dynamics
            )
        self._validate_config()

        # Capability decides the vision attention backend: flash-attn 2 when
        # installed and usable, otherwise PyTorch SDPA. No switches.
        from transformers.utils import is_flash_attn_2_available

        self.vision_config._attn_implementation = (
            "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
        )

    def _validate_config(self):
        if self._skip_validation:
            return

        vc = self.vla_config
        from wall_x.model.physical_dynamics.config import (
            resolve_physical_dynamics_config,
        )

        pd_cfg = resolve_physical_dynamics_config(vc)
        if pd_cfg.enabled:
            if vc.action_linear_attention:
                raise ValueError(
                    "Physical Dynamics requires action_linear_attention=False "
                    "(flow tokens must bypass the GatedDeltaNet scan)"
                )
            if not vc.use_x_pred or not vc.use_x_loss:
                raise ValueError(
                    "Physical Dynamics requires use_x_pred=True and use_x_loss=True"
                )

        # The first VLA input dimension must match the text hidden size.
        if self.vla_config.dim_inputs[0] != self.text_config.hidden_size:
            raise ValueError(
                f"`vla_config.dim_inputs[0]` ({self.vla_config.dim_inputs[0]}) "
                f"must equal `text_config.hidden_size` ({self.text_config.hidden_size})."
            )
        if self.vision_config.out_hidden_size != self.text_config.hidden_size:
            raise ValueError(
                f"`vision_config.out_hidden_size` "
                f"({self.vision_config.out_hidden_size}) must equal "
                f"`text_config.hidden_size` ({self.text_config.hidden_size})."
            )

        # use_adarms must be enabled. flash_attention_2 cannot support
        # non-causal action masks in this implementation.
        if not self.vla_config.use_adarms:
            raise ValueError("`vla_config.use_adarms` must be True.")
        if (
            self._attn_implementation == "flash_attention_2"
            and not self.vla_config.causal_action_attention_mask
        ):
            raise ValueError(
                "`vla_config.causal_action_attention_mask` must be True when "
                "`_attn_implementation` is `flash_attention_2`."
            )

        # Flash mask attention requires action linear attention to be disabled.
        if (
            self._attn_implementation in {"flash_mask", "flash_mask_ki"}
            and self.vla_config.action_linear_attention
        ):
            raise ValueError(
                "`vla_config.action_linear_attention` must be False when "
                "`_attn_implementation` is `flash_mask` or `flash_mask_ki`."
            )

    def update_model_config(self, train_config):
        data_config = train_config.get("data", train_config)
        if (train_config.get("action_interleave") or {}).get("enabled"):
            raise NotImplementedError(
                "WALL-OSS-1.0 does not support action interleaving"
            )
        self.vla_config.use_state_string_representation = data_config.get(
            "use_state_string_representation", False
        )
        self.vla_config.ar_loss_weight = train_config.get("ar_loss_weight", 1.0)
        self.vla_config.flow_loss_weight = float(
            train_config.get(
                "flow_loss_weight", getattr(self.vla_config, "flow_loss_weight", 1.0)
            )
        )
        _tc_a2l = train_config.get("a2l_vqa_ce_weight")
        if _tc_a2l is not None:
            self.vla_config.a2l_vqa_ce_weight = float(_tc_a2l)
        _tc_lmon = train_config.get("enable_lang_grounding_monitor")
        if _tc_lmon is not None:
            self.vla_config.enable_lang_grounding_monitor = bool(_tc_lmon)
        _tc_vcomp = train_config.get(
            "vlm_token_compaction",
            (
                (train_config.get("model", {}) or {}).get("vlm_token_compaction")
                if isinstance(train_config.get("model"), dict)
                else None
            ),
        )
        if _tc_vcomp is not None:
            self.vla_config.vlm_token_compaction = bool(_tc_vcomp)
        self.vla_config.dof_config = train_config["dof_config"]
        self.vla_config.agent_pos_config = train_config["agent_pos_config"]
        self.vla_config.action_horizon_flow = data_config.get("action_horizon_flow", 32)
        self.vla_config.num_flow_samples = data_config.get("num_flow_samples", 1)
        self.vla_config.rtc_train = data_config.get("rtc_train", None)
        self.vla_config.use_per_token_tau = data_config.get("use_per_token_tau", False)
        self.vla_config.rtc_rope_gap = data_config.get("rtc_rope_gap", 0)

        model_section = train_config.get("model", {}) or {}
        raw_pd = (
            model_section.get("physical_dynamics")
            if isinstance(model_section, dict)
            and model_section.get("physical_dynamics") is not None
            else train_config.get(
                "physical_dynamics",
                (
                    model_section.get("cerebellum")
                    if isinstance(model_section, dict)
                    and model_section.get("cerebellum") is not None
                    else train_config.get("cerebellum")
                ),
            )
        )
        if raw_pd is not None:
            from wall_x.model.physical_dynamics.config import (
                normalize_physical_dynamics_mapping,
            )

            self.vla_config.physical_dynamics = normalize_physical_dynamics_mapping(
                raw_pd
            )
        if hasattr(self.text_config, "vla_config"):
            self.text_config.vla_config.physical_dynamics = (
                self.vla_config.physical_dynamics
            )

        attn_impl = train_config.get(
            "_attn_implementation", train_config.get("attn_implementation")
        )
        if attn_impl is not None:
            self._attn_implementation = attn_impl

        # attn_deterministic derived from the single hyperparams.deterministic_algorithms
        # switch (MR !556 review) — one knob turns determinism on across all paths.
        attn_deterministic = train_config.get("hyperparams", {}).get(
            "deterministic_algorithms", False
        )
        self.attn_deterministic = attn_deterministic
        self.text_config.attn_deterministic = attn_deterministic
        self.vision_config.attn_deterministic = attn_deterministic
        self.vla_config.attn_deterministic = attn_deterministic
        if attn_deterministic:
            os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
        else:
            os.environ.pop("FLASH_ATTENTION_DETERMINISTIC", None)

        # The training YAML may override the backend loaded from config.json;
        # validate the effective configuration rather than only the original.
        self._validate_config()

    @property
    def use_state_string_representation(self):
        return self.vla_config.use_state_string_representation

    @property
    def vocab_size(self):
        return self.text_config.vocab_size

    @property
    def ar_loss_weight(self):
        return self.vla_config.ar_loss_weight


__all__ = [
    "Qwen3_5Config",
    "Qwen3_5TextConfig",
    "VLAConfig",
]
