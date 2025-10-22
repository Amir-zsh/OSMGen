# Based on https://github.com/huggingface/diffusers/blob/v0.32.2/src/diffusers/models/controlnet.py

from diffusers.models.controlnet import ControlNetModel, ControlNetOutput

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import functional as F

from diffusers.configuration_utils import register_to_config
from diffusers.utils import logging
from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
from date2vec import Date2Vec
from satclip.load import get_satclip
from huggingface_hub import hf_hub_download


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

class ExtendedControlNetModel(ControlNetModel):
    """
    An extended ControlNet model that accepts two condition images and
    additional date and location embeddings.

    Args:
        date_embed_dim (`int`, *optional*, defaults to None):
            Dimension of the pre-encoded date embeddings. If provided, a projection layer
            will be added to match `time_embed_dim`.
        location_embed_dim (`int`, *optional*, defaults to None):
            Dimension of the pre-encoded location embeddings. If provided, a projection layer
            will be added to match `time_embed_dim`.
        # Inherits all other args from ControlNetModel
    """

    @register_to_config
    def __init__(
        self,
        in_channels: int = 4,
        conditioning_channels: int = 3,
        flip_sin_to_cos: bool = True,
        freq_shift: int = 0,
        down_block_types: Tuple[str, ...] = (
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ),
        mid_block_type: Optional[str] = "UNetMidBlock2DCrossAttn",
        only_cross_attention: Union[bool, Tuple[bool]] = False,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        layers_per_block: int = 2,
        downsample_padding: int = 1,
        mid_block_scale_factor: float = 1,
        act_fn: str = "silu",
        norm_num_groups: Optional[int] = 32,
        norm_eps: float = 1e-5,
        cross_attention_dim: int = 1280,
        transformer_layers_per_block: Union[int, Tuple[int, ...]] = 1,
        encoder_hid_dim: Optional[int] = None,
        encoder_hid_dim_type: Optional[str] = None,
        attention_head_dim: Union[int, Tuple[int, ...]] = 8,
        num_attention_heads: Optional[Union[int, Tuple[int, ...]]] = None,
        use_linear_projection: bool = False,
        class_embed_type: Optional[str] = None,
        addition_embed_type: Optional[str] = None,
        addition_time_embed_dim: Optional[int] = None,
        num_class_embeds: Optional[int] = None,
        upcast_attention: bool = False,
        resnet_time_scale_shift: str = "default",
        projection_class_embeddings_input_dim: Optional[int] = None,
        controlnet_conditioning_channel_order: str = "rgb",
        conditioning_embedding_out_channels: Optional[Tuple[int, ...]] = (16, 32, 96, 256),
        global_pool_conditions: bool = False,
        addition_embed_type_num_heads: int = 64
    ):
        # Initialize the parent class FIRST
        # Note: We pass conditioning_channels which defines the channels for EACH condition image
        # The ControlNetConditioningEmbedding will handle this input channel size.
        # print(f"args: {args}")
        # print(f"kwargs: {kwargs}")

        # Call super with all arguments
        super().__init__(
            in_channels=in_channels,
            conditioning_channels=conditioning_channels,
            flip_sin_to_cos=flip_sin_to_cos,
            freq_shift=freq_shift,
            down_block_types=down_block_types,
            mid_block_type=mid_block_type,
            only_cross_attention=only_cross_attention,
            block_out_channels=block_out_channels,
            layers_per_block=layers_per_block,
            downsample_padding=downsample_padding,
            mid_block_scale_factor=mid_block_scale_factor,
            act_fn=act_fn,
            norm_num_groups=norm_num_groups,
            norm_eps=norm_eps,
            cross_attention_dim=cross_attention_dim,
            transformer_layers_per_block=transformer_layers_per_block,
            encoder_hid_dim=encoder_hid_dim,
            encoder_hid_dim_type=encoder_hid_dim_type,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            use_linear_projection=use_linear_projection,
            class_embed_type=class_embed_type,
            addition_embed_type=addition_embed_type,
            addition_time_embed_dim=addition_time_embed_dim,
            num_class_embeds=num_class_embeds,
            upcast_attention=upcast_attention,
            resnet_time_scale_shift=resnet_time_scale_shift,
            projection_class_embeddings_input_dim=projection_class_embeddings_input_dim,
            controlnet_conditioning_channel_order=controlnet_conditioning_channel_order,
            conditioning_embedding_out_channels=conditioning_embedding_out_channels,
            global_pool_conditions=global_pool_conditions,
            addition_embed_type_num_heads=addition_embed_type_num_heads
        )


        date_embed_dim = 64
        location_embed_dim = 256
        self.date_encoder = Date2Vec(k=64, act="cos")
        self.date_encoder.load_state_dict(torch.load("../weights/d2v_model/d2v_model_pretrained.pth"))
        self.location_encoder = get_satclip(
            hf_hub_download("microsoft/SatCLIP-ResNet18-L40", "satclip-resnet18-l40.ckpt"),
        )

        self.date_encoder = self.date_encoder.half()
        self.location_encoder = self.location_encoder

        # --- Add projection layers for date and location embeddings ---
        time_embed_dim = block_out_channels[0] * 4 # Get time_embed_dim from parent setup

        self.date_proj = None
        if date_embed_dim is not None:
            self.date_proj = nn.Linear(date_embed_dim, time_embed_dim)
            nn.init.zeros_(self.date_proj.weight) # Initialize projection to zero initially
            nn.init.zeros_(self.date_proj.bias)

        self.location_proj = None
        if location_embed_dim is not None:
            self.location_proj = nn.Linear(location_embed_dim, time_embed_dim)
            nn.init.zeros_(self.location_proj.weight) # Initialize projection to zero initially
            nn.init.zeros_(self.location_proj.bias)


        cond_emb_channels = block_out_channels[0]
        # 1x1 Conv to fuse concatenated embeddings (channel dim: 2*C -> C)
        self.fusion_conv = nn.Conv2d(cond_emb_channels * 2, cond_emb_channels, kernel_size=1)
    
    def load_date_encoder(self, path="../weights/d2v_model/d2v_model_pretrained.pth"):
        """
        Load the date encoder from a specified path.
        Args:
            path (`str`):
                Path to the pre-trained date encoder weights.
        """
        self.date_encoder.load_state_dict(torch.load(path))
        logger.info(f"Date encoder loaded from {path}")
        self.date_encoder = self.date_encoder.half()


    def load_location_encoder(self):
        self.location_encoder = get_satclip(
            hf_hub_download("microsoft/SatCLIP-ResNet18-L40", "satclip-resnet18-l40.ckpt"),
        )


    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        encoder_hidden_states: torch.Tensor,
        # --- Modified Args ---
        controlnet_cond_1: torch.Tensor, # First condition image
        controlnet_cond_2: torch.Tensor, # Second condition image
        date_cond: Optional[torch.Tensor] = None, # Date embedding
        location_cond: Optional[torch.Tensor] = None, # Location embedding
        # --- Original Args ---
        conditioning_scale: float = 1.0,
        class_labels: Optional[torch.Tensor] = None,
        timestep_cond: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guess_mode: bool = False,
        return_dict: bool = True,
    ) -> Union[ControlNetOutput, Tuple[Tuple[torch.Tensor, ...], torch.Tensor]]:

        with torch.no_grad():
            date_embedding =  self.date_encoder.encode(date_cond)
        
        with torch.no_grad():
            location_embedding = self.location_encoder(location_cond.double())

        # Assert no NaN or inf in the embedding 
        if torch.isnan(date_embedding).any() or torch.isinf(date_embedding).any():
            raise ValueError("date_embedding contains NaN or inf values")

        channel_order = self.config.controlnet_conditioning_channel_order
        if channel_order == "bgr":
            controlnet_cond_1 = torch.flip(controlnet_cond_1, dims=[1])
            controlnet_cond_2 = torch.flip(controlnet_cond_2, dims=[1])
        elif channel_order != "rgb":
             raise ValueError(f"unknown `controlnet_conditioning_channel_order`: {channel_order}")

        # prepare attention_mask
        if attention_mask is not None:
            attention_mask = (1 - attention_mask.to(sample.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            is_mps = sample.device.type == "mps"
            is_npu = sample.device.type == "npu"
            if isinstance(timestep, float):
                dtype = torch.float32 if (is_mps or is_npu) else torch.float64
            else:
                dtype = torch.int32 if (is_mps or is_npu) else torch.int64
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        timesteps = timesteps.expand(sample.shape[0])
        t_emb = self.time_proj(timesteps)
        t_emb = t_emb.to(dtype=sample.dtype)
        emb = self.time_embedding(t_emb, timestep_cond)

        # --- Incorporate Class Embeddings (if configured) ---
        if self.class_embedding is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when num_class_embeds > 0")
            if self.config.class_embed_type == "timestep":
                class_labels = self.time_proj(class_labels)
            class_emb = self.class_embedding(class_labels).to(dtype=sample.dtype)
            emb = emb + class_emb

        # --- Incorporate Added Conditions Embeddings (e.g., text_embeds for SDXL) ---
        aug_emb = None
        if self.config.addition_embed_type is not None:
            # Logic copied from original ControlNetModel forward pass
            # Handles "text", "text_image", "text_time" types
            if self.config.addition_embed_type == "text":
                if "text_embeds" not in added_cond_kwargs:
                     raise ValueError(
                         f"{self.__class__} has the config param `addition_embed_type` set to 'text' which requires the keyword argument `text_embeds` to be passed in `added_cond_kwargs`"
                     )
                text_embeds = added_cond_kwargs.get("text_embeds")
                if hasattr(self, "add_embedding") and self.add_embedding is not None:
                    aug_emb = self.add_embedding(text_embeds)

            elif self.config.addition_embed_type == "text_image":
                # Similar logic needing text_embeds and image_embeds
                raise NotImplementedError("text_image addition_embed_type handling for extended model not fully shown here, adapt as needed.")

            elif self.config.addition_embed_type == "text_time":
                if "text_embeds" not in added_cond_kwargs or "time_ids" not in added_cond_kwargs:
                     raise ValueError(
                         f"{self.__class__} has the config param `addition_embed_type` set to 'text_time' which requires the keyword arguments `text_embeds` and `time_ids` to be passed in `added_cond_kwargs`"
                     )
                text_embeds = added_cond_kwargs.get("text_embeds")
                time_ids = added_cond_kwargs.get("time_ids")
                time_embeds = self.add_time_proj(time_ids.flatten())
                time_embeds = time_embeds.reshape((text_embeds.shape[0], -1))
                add_embeds = torch.concat([text_embeds, time_embeds], dim=-1)
                add_embeds = add_embeds.to(emb.dtype)
                if hasattr(self, "add_embedding") and self.add_embedding is not None:
                    aug_emb = self.add_embedding(add_embeds)

            emb = emb + aug_emb if aug_emb is not None else emb

        # # --- Incorporate Date and Location Embeddings ---
        projected_date_emb = self.date_proj(date_embedding.to(emb.dtype))
        emb = emb + projected_date_emb



        projected_location_emb = self.location_proj(location_embedding.to(emb.dtype))
        emb = emb + projected_location_emb

        # 2. pre-process input sample
        sample = self.conv_in(sample)

        cond_embedding_1 = self.controlnet_cond_embedding(controlnet_cond_1)
        cond_embedding_2 = self.controlnet_cond_embedding(controlnet_cond_2)    
        # Concatenate along the channel dimension (dim=1)
        concatenated_cond_embedding = torch.cat([cond_embedding_1, cond_embedding_2], dim=1)

        # Apply the 1x1 convolution to fuse the embeddings
        fused_cond_embedding = self.fusion_conv(concatenated_cond_embedding)

        # Add fused conditioning to the sample
        sample = sample + fused_cond_embedding

        # 3. down blocks - Pass the modified 'emb'
        down_block_res_samples = (sample,)
        for downsample_block in self.down_blocks:
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb, # Use modified emb
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample, res_samples = downsample_block(hidden_states=sample, temb=emb) # Use modified emb

            down_block_res_samples += res_samples
    

        # 4. mid block - Pass the modified 'emb'
        if self.mid_block is not None:
            if hasattr(self.mid_block, "has_cross_attention") and self.mid_block.has_cross_attention:
                sample = self.mid_block(
                    sample,
                    emb, # Use modified emb
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    cross_attention_kwargs=cross_attention_kwargs,
                )
            else:
                sample = self.mid_block(sample, emb) # Use modified emb

        # 5. Control net blocks (no change needed here, operates on internal states)
        controlnet_down_block_res_samples = ()
        for down_block_res_sample, controlnet_block in zip(down_block_res_samples, self.controlnet_down_blocks):
            down_block_res_sample = controlnet_block(down_block_res_sample)
            controlnet_down_block_res_samples = controlnet_down_block_res_samples + (down_block_res_sample,)

        down_block_res_samples = controlnet_down_block_res_samples
        mid_block_res_sample = self.controlnet_mid_block(sample)


        # 6. scaling (no change needed here)
        if guess_mode and not self.config.global_pool_conditions:
            scales = torch.logspace(-1, 0, len(down_block_res_samples) + 1, device=sample.device) # 0.1 to 1.0
            scales = scales * conditioning_scale
            down_block_res_samples = [sample * scale for sample, scale in zip(down_block_res_samples, scales)]
            mid_block_res_sample = mid_block_res_sample * scales[-1] # last one
        else:
            down_block_res_samples = [sample * conditioning_scale for sample in down_block_res_samples]
            mid_block_res_sample = mid_block_res_sample * conditioning_scale

        if self.config.global_pool_conditions:
            down_block_res_samples = [
                torch.mean(sample, dim=(2, 3), keepdim=True) for sample in down_block_res_samples
            ]
            mid_block_res_sample = torch.mean(mid_block_res_sample, dim=(2, 3), keepdim=True)

        if not return_dict:
            return (down_block_res_samples, mid_block_res_sample)

        return ControlNetOutput(
            down_block_res_samples=down_block_res_samples, mid_block_res_sample=mid_block_res_sample
        )

    @classmethod
    def from_unet(
        cls,
        unet: UNet2DConditionModel,
        # --- New Args for Extended Model (Optional, with defaults) ---
        # --- Original Args ---
        controlnet_conditioning_channel_order: str = "rgb",
        conditioning_embedding_out_channels: Optional[Tuple[int, ...]] = (16, 32, 96, 256),
        load_weights_from_unet: bool = True,
        conditioning_channels: int = 3,
    ):
        r"""
        Instantiate a [`ExtendedControlNetModel`] from [`UNet2DConditionModel`].

        Parameters:
            unet (`UNet2DConditionModel`): The UNet model weights to copy.
            # --- New Args ---
            date_embed_dim (`int`, *optional*, defaults to `None`).
            location_embed_dim (`int`, *optional*, defaults to `None`).
            # --- Original Args ---
            controlnet_conditioning_channel_order (`str`, defaults to `"rgb"`).
            conditioning_embedding_out_channels (`tuple[int]`, *optional*, defaults to `(16, 32, 96, 256)`).
            load_weights_from_unet (`bool`, defaults to `True`).
            conditioning_channels (`int`, defaults to `3`): Channels for EACH condition image.
        """
        # Extract config from UNet (similar to original ControlNetModel.from_unet)
        transformer_layers_per_block = (
            unet.config.transformer_layers_per_block if "transformer_layers_per_block" in unet.config else 1
        )
        encoder_hid_dim = unet.config.encoder_hid_dim if "encoder_hid_dim" in unet.config else None
        encoder_hid_dim_type = unet.config.encoder_hid_dim_type if "encoder_hid_dim_type" in unet.config else None
        addition_embed_type = unet.config.addition_embed_type if "addition_embed_type" in unet.config else None
        addition_time_embed_dim = (
            unet.config.addition_time_embed_dim if "addition_time_embed_dim" in unet.config else None
        )
        addition_embed_type_num_heads = (
             unet.config.addition_embed_type_num_heads if "addition_embed_type_num_heads" in unet.config else 64
        )


        # Instantiate the ExtendedControlNetModel using UNet config and new args
        controlnet = cls(
             # --- Args copied from UNet Config ---
            transformer_layers_per_block=transformer_layers_per_block,
            encoder_hid_dim=encoder_hid_dim,
            encoder_hid_dim_type=encoder_hid_dim_type,
            addition_embed_type=addition_embed_type,
            addition_time_embed_dim=addition_time_embed_dim,
            addition_embed_type_num_heads=addition_embed_type_num_heads, # Pass this
            in_channels=unet.config.in_channels,
            flip_sin_to_cos=unet.config.flip_sin_to_cos,
            freq_shift=unet.config.freq_shift,
            down_block_types=unet.config.down_block_types,
            mid_block_type=unet.config.mid_block_type, # Make sure mid_block_type is included
            only_cross_attention=unet.config.only_cross_attention,
            block_out_channels=unet.config.block_out_channels,
            layers_per_block=unet.config.layers_per_block,
            downsample_padding=unet.config.downsample_padding,
            mid_block_scale_factor=unet.config.mid_block_scale_factor,
            act_fn=unet.config.act_fn,
            norm_num_groups=unet.config.norm_num_groups,
            norm_eps=unet.config.norm_eps,
            cross_attention_dim=unet.config.cross_attention_dim,
            attention_head_dim=unet.config.attention_head_dim,
            num_attention_heads=unet.config.num_attention_heads,
            use_linear_projection=unet.config.use_linear_projection,
            class_embed_type=unet.config.class_embed_type,
            num_class_embeds=unet.config.num_class_embeds,
            upcast_attention=unet.config.upcast_attention,
            resnet_time_scale_shift=unet.config.resnet_time_scale_shift,
            projection_class_embeddings_input_dim=unet.config.projection_class_embeddings_input_dim,
            # --- Args passed directly ---
            controlnet_conditioning_channel_order=controlnet_conditioning_channel_order,
            conditioning_embedding_out_channels=conditioning_embedding_out_channels,
            conditioning_channels=conditioning_channels,
        )

        # Load weights if requested (only loads matching layers)
        if load_weights_from_unet:
            # Use strict=False to ignore non-matching keys (like our new proj layers)
            controlnet.load_state_dict(unet.state_dict(), strict=False)
        return controlnet