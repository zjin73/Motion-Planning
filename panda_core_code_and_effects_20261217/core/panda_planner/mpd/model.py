from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


class Mish(nn.Module):
    """Mish written from primitive operations for CUDA/MPS parity."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value * torch.tanh(torch.nn.functional.softplus(value))


def group_count(channels: int, target: int = 8) -> int:
    for groups in range(min(target, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        scale = math.log(10000.0) / max(half - 1, 1)
        frequency = torch.exp(torch.arange(half, device=value.device, dtype=value.dtype) * -scale)
        argument = value[:, None] * frequency[None, :]
        return torch.cat([argument.sin(), argument.cos()], dim=-1)


class TimeEncoder(nn.Module):
    def __init__(self, dimension: int = 32, output_dimension: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            SinusoidalPositionEmbedding(dimension),
            nn.Linear(dimension, dimension * 4),
            Mish(),
            nn.Linear(dimension * 4, output_dimension),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        return self.network(timestep)


class MLP(nn.Module):
    def __init__(self, input_dimension: int, output_dimension: int, hidden_dimension: int, layers: int, activation=nn.ReLU):
        super().__init__()
        modules: list[nn.Module] = [nn.Linear(input_dimension, hidden_dimension), activation()]
        for _ in range(layers):
            modules.extend([nn.Linear(hidden_dimension, hidden_dimension), activation()])
        modules.append(nn.Linear(hidden_dimension, output_dimension))
        self.network = nn.Sequential(*modules)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class ContextEncoder(nn.Module):
    """Paper context: start joint vector plus flattened goal pose."""

    def __init__(self, output_dimension: int = 128, layers: int = 2):
        super().__init__()
        self.q_encoder = MLP(7, output_dimension, output_dimension, layers, nn.ReLU)
        self.pose_encoder = MLP(12, output_dimension, output_dimension, layers, nn.ReLU)
        self.combined = MLP(output_dimension * 2, output_dimension, output_dimension, 1, nn.ReLU)
        self.output_dimension = output_dimension

    def forward(self, q_start: torch.Tensor, goal_position: torch.Tensor, goal_rotation: torch.Tensor) -> torch.Tensor:
        pose = torch.cat([goal_rotation.reshape(goal_rotation.shape[0], 9), goal_position], dim=-1)
        return self.combined(torch.cat([self.q_encoder(q_start), self.pose_encoder(pose)], dim=-1))


class Conv1DBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(group_count(out_channels), out_channels),
            Mish(),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.network(value)


class FiLMResidualTemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, conditioning_dimension: int):
        super().__init__()
        self.block1 = Conv1DBlock(in_channels, out_channels)
        self.block2 = Conv1DBlock(out_channels, out_channels)
        self.condition = nn.Sequential(Mish(), nn.Linear(conditioning_dimension, 2 * out_channels))
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.out_channels = out_channels

    def forward(self, value: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        hidden = self.block1(value)
        scale, bias = self.condition(conditioning).chunk(2, dim=-1)
        hidden = scale.unsqueeze(-1) * hidden + bias.unsqueeze(-1)
        return self.block2(hidden) + self.residual(value)


class Downsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, stride=2, padding=1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv(value)


class Upsample1D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, 4, stride=2, padding=1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv(value)


class TemporalUNet(nn.Module):
    """Conditional 1-D U-Net adapted from the authors' MIT implementation."""

    def __init__(
        self,
        state_dimension: int = 7,
        input_dimension: int = 32,
        dimension_multipliers: tuple[int, ...] = (1, 2, 4, 8),
        context_dimension: int = 128,
        time_dimension: int = 32,
    ):
        super().__init__()
        dimensions = [state_dimension, *[input_dimension * value for value in dimension_multipliers]]
        pairs = list(zip(dimensions[:-1], dimensions[1:]))
        conditioning_dimension = context_dimension + time_dimension
        self.time_encoder = TimeEncoder(32, time_dimension)
        self.downs = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(pairs):
            self.downs.append(
                nn.ModuleList(
                    [
                        FiLMResidualTemporalBlock(dim_in, dim_out, conditioning_dimension),
                        FiLMResidualTemporalBlock(dim_out, dim_out, conditioning_dimension),
                        Downsample1D(dim_out) if index < len(pairs) - 1 else nn.Identity(),
                    ]
                )
            )
        middle = dimensions[-1]
        self.middle1 = FiLMResidualTemporalBlock(middle, middle, conditioning_dimension)
        self.middle2 = FiLMResidualTemporalBlock(middle, middle, conditioning_dimension)
        self.ups = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(reversed(pairs[1:])):
            self.ups.append(
                nn.ModuleList(
                    [
                        FiLMResidualTemporalBlock(dim_out * 2, dim_in, conditioning_dimension),
                        FiLMResidualTemporalBlock(dim_in, dim_in, conditioning_dimension),
                        Upsample1D(dim_in),
                    ]
                )
            )
        self.final = nn.Sequential(Conv1DBlock(input_dimension, input_dimension), nn.Conv1d(input_dimension, state_dimension, 1))

    def forward(self, value: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        conditioning = torch.cat([self.time_encoder(timestep), context], dim=-1)
        hidden = value.transpose(1, 2)
        skips = []
        for block1, block2, downsample in self.downs:
            hidden = block1(hidden, conditioning)
            hidden = block2(hidden, conditioning)
            skips.append(hidden)
            hidden = downsample(hidden)
        hidden = self.middle1(hidden, conditioning)
        hidden = self.middle2(hidden, conditioning)
        for block1, block2, upsample in self.ups:
            skip = skips.pop()
            if hidden.shape[-1] != skip.shape[-1]:
                raise ValueError("U-Net horizon must be aligned to 8; no hidden resampling is allowed")
            hidden = torch.cat([hidden, skip], dim=1)
            hidden = block1(hidden, conditioning)
            hidden = block2(hidden, conditioning)
            hidden = upsample(hidden)
        return self.final(hidden).transpose(1, 2)


class MPDDenoiser(nn.Module):
    def __init__(self, network_cfg: dict[str, Any]):
        super().__init__()
        context_dimension = int(network_cfg["context_combined_output_dim"])
        self.context = ContextEncoder(context_dimension, int(network_cfg["context_q_layers"]))
        self.unet = TemporalUNet(
            state_dimension=7,
            input_dimension=int(network_cfg["unet_input_dim"]),
            dimension_multipliers=tuple(int(v) for v in network_cfg["unet_dim_multipliers"]),
            context_dimension=context_dimension,
            time_dimension=int(network_cfg["time_embedding_dim"]),
        )

    def forward(
        self,
        noisy_control_points: torch.Tensor,
        timestep: torch.Tensor,
        q_start: torch.Tensor,
        goal_position: torch.Tensor,
        goal_rotation: torch.Tensor,
    ) -> torch.Tensor:
        context = self.context(q_start, goal_position, goal_rotation)
        return self.unet(noisy_control_points, timestep, context)


def parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))
