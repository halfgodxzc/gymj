from dataclasses import dataclass, replace

import torch
from torch import nn
import torch.nn.functional as F

from ._gymj import ACTION_SPACE_SIZE, MAX_DISCARD_EVENTS, TILE_TYPE_COUNT
from .kan_adapter import KAN_ADAPTER_FEATURE_DIM
from .v4_features import (
    V4_ANKAN_TYPE,
    V4_ACTION_FAMILY_COUNT,
    V4_ACTION_SCALAR_DIM,
    V4_ACTION_TYPE_COUNT,
    V4_DAIMINKAN_TYPE,
    V4_DISCARD_TYPE,
    V4_DRAW_KIND_COUNT,
    V4_CONTEXT_DIM,
    V4_HAND_SUMMARY_DIM,
    V4_HAND_TILE_DIM,
    V4_KAKAN_TYPE,
    V4_MELD_TYPE_COUNT,
    V4_PHASE_COUNT,
    V4_PLAYER_COUNT,
    V4_PLAYER_PAD,
    V4_PLAYER_SUMMARY_DIM,
    V4_PLAYER_TILE_DIM,
    V4_PON_TYPE,
    V4_PROGRESS_DIM,
    V4_RON_TYPE,
    V4_TILE_PAD,
    V4_TSUMO_TYPE,
    V4TensorBatch,
)


V4_BASE_ACTOR_ARCHITECTURE_VERSION = 1
V4_KAN_ADAPTER_ARCHITECTURE_VERSION = 2
V4_DISCARD_ADAPTER_ARCHITECTURE_VERSION = 3
V4_CHONGFENG_ADAPTER_ARCHITECTURE_VERSION = 4
V4_DEFENSE_ADAPTER_ARCHITECTURE_VERSION = 5
V4_EARLY_DISCARD_ADAPTER_ARCHITECTURE_VERSION = 6
V4_PON_ADAPTER_ARCHITECTURE_VERSION = 7
V4_WAIT_DEFENSE_ADAPTER_ARCHITECTURE_VERSION = 8
V4_ACTOR_ARCHITECTURE_VERSION = V4_KAN_ADAPTER_ARCHITECTURE_VERSION
DISCARD_ADAPTER_FEATURE_DIM = 28
CHONGFENG_ADAPTER_FEATURE_DIM = 20
DEFENSE_ADAPTER_FEATURE_DIM = 31
EARLY_DISCARD_ADAPTER_FEATURE_DIM = 22
PON_ADAPTER_FEATURE_DIM = 24
WAIT_DEFENSE_TILE_DIM = 20
WAIT_DEFENSE_CTX_DIM = 21
WAIT_DEFENSE_MAX_OPP_SEQ = 20
V4_PON_ACTION_ID = 81
V4_DAIMINKAN_ACTION_ID = 82
V4_PASS_ACTION_ID = 85


@dataclass(frozen=True)
class V4ActorConfig:
    tile_embedding_dim: int = 16
    player_embedding_dim: int = 8
    action_type_embedding_dim: int = 16
    draw_embedding_dim: int = 8
    phase_embedding_dim: int = 8
    ready_embedding_dim: int = 8
    meld_type_embedding_dim: int = 8
    discard_hidden_dim: int = 48
    player_discard_hidden_dim: int = 32
    meld_event_hidden_dim: int = 32
    hand_tile_hidden_dim: int = 64
    hand_summary_hidden_dim: int = 64
    hand_output_dim: int = 128
    player_tile_hidden_dim: int = 32
    player_summary_hidden_dim: int = 32
    player_output_dim: int = 64
    progress_hidden_dim: int = 64
    state_hidden_dim: int = 256
    action_scalar_hidden_dim: int = 64
    action_hidden_dim: int = 128
    family_hidden_dim: int = 128
    kan_adapter_enabled: bool = False
    kan_adapter_feature_hidden_dim: int = 32
    kan_adapter_hidden_dim: int = 128
    kan_adapter_initial_delta: float = -4.0
    discard_adapter_enabled: bool = False
    discard_adapter_hidden_dim: int = 64
    discard_adapter_context_dim: int = 0
    chongfeng_adapter_enabled: bool = False
    chongfeng_adapter_hidden_dim: int = 48
    defense_adapter_enabled: bool = False
    defense_adapter_hidden_dim: int = 48
    early_discard_adapter_enabled: bool = False
    early_discard_adapter_hidden_dim: int = 48
    pon_adapter_enabled: bool = False
    pon_adapter_hidden_dim: int = 48
    wait_defense_adapter_enabled: bool = False
    wait_defense_hidden_dim: int = 64
    wait_defense_p_min: float = 0.05
    wait_defense_lam_ron: float = 18.0
    dropout: float = 0.1


def _mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
        nn.GELU(),
    )


class HandPatternEncoder(nn.Module):
    def __init__(self, config: V4ActorConfig):
        super().__init__()
        tile_input = V4_HAND_TILE_DIM + config.tile_embedding_dim
        self.tile_encoder = _mlp(
            tile_input,
            config.hand_tile_hidden_dim,
            config.hand_tile_hidden_dim,
            config.dropout,
        )
        self.summary_encoder = _mlp(
            V4_HAND_SUMMARY_DIM,
            config.hand_summary_hidden_dim,
            config.hand_summary_hidden_dim,
            config.dropout,
        )
        combined_dim = (
            2 * config.hand_tile_hidden_dim
            + config.hand_summary_hidden_dim
        )
        self.output = nn.Sequential(
            nn.Linear(combined_dim, config.hand_output_dim),
            nn.GELU(),
            nn.LayerNorm(config.hand_output_dim),
        )

    def forward(
        self,
        summary: torch.Tensor,
        tiles: torch.Tensor,
        tile_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        prefix = tiles.shape[:-2]
        expected_summary = (*prefix, V4_HAND_SUMMARY_DIM)
        expected_tiles = (*prefix, TILE_TYPE_COUNT, V4_HAND_TILE_DIM)
        if tuple(summary.shape) != expected_summary:
            raise ValueError(f"hand summary must have shape {expected_summary}")
        if tuple(tiles.shape) != expected_tiles:
            raise ValueError(f"hand tiles must have shape {expected_tiles}")
        embedding_shape = (
            *((1,) * len(prefix)),
            TILE_TYPE_COUNT,
            tile_embeddings.shape[-1],
        )
        expanded_embeddings = tile_embeddings.view(embedding_shape).expand(
            *prefix,
            TILE_TYPE_COUNT,
            tile_embeddings.shape[-1],
        )
        tile_tokens = self.tile_encoder(
            torch.cat((tiles, expanded_embeddings), dim=-1)
        )
        pooled = torch.cat(
            (tile_tokens.mean(dim=-2), tile_tokens.amax(dim=-2)),
            dim=-1,
        )
        summary_token = self.summary_encoder(summary)
        return self.output(torch.cat((pooled, summary_token), dim=-1))


class PublicPlayerEncoder(nn.Module):
    def __init__(self, config: V4ActorConfig):
        super().__init__()
        self.tile_encoder = _mlp(
            V4_PLAYER_TILE_DIM + config.tile_embedding_dim,
            config.player_tile_hidden_dim,
            config.player_tile_hidden_dim,
            config.dropout,
        )
        self.summary_encoder = _mlp(
            V4_PLAYER_SUMMARY_DIM,
            config.player_summary_hidden_dim,
            config.player_summary_hidden_dim,
            config.dropout,
        )
        combined_dim = (
            2 * config.player_tile_hidden_dim
            + config.player_summary_hidden_dim
            + config.player_embedding_dim
            + config.player_discard_hidden_dim
            + config.meld_event_hidden_dim
            + config.ready_embedding_dim
        )
        self.output = nn.Sequential(
            nn.Linear(combined_dim, config.player_output_dim),
            nn.GELU(),
            nn.LayerNorm(config.player_output_dim),
        )

    def forward(
        self,
        tiles: torch.Tensor,
        summary: torch.Tensor,
        tile_embeddings: torch.Tensor,
        player_embeddings: torch.Tensor,
        discard_profiles: torch.Tensor,
        meld_profiles: torch.Tensor,
        ready_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        batch = tiles.shape[0]
        expected_tiles = (
            batch,
            V4_PLAYER_COUNT,
            TILE_TYPE_COUNT,
            V4_PLAYER_TILE_DIM,
        )
        expected_summary = (
            batch,
            V4_PLAYER_COUNT,
            V4_PLAYER_SUMMARY_DIM,
        )
        if tuple(tiles.shape) != expected_tiles:
            raise ValueError(f"player tiles must have shape {expected_tiles}")
        if tuple(summary.shape) != expected_summary:
            raise ValueError(f"player summary must have shape {expected_summary}")
        tile_ids = tile_embeddings.view(
            1,
            1,
            TILE_TYPE_COUNT,
            -1,
        ).expand(batch, V4_PLAYER_COUNT, TILE_TYPE_COUNT, -1)
        tile_tokens = self.tile_encoder(torch.cat((tiles, tile_ids), dim=-1))
        pooled = torch.cat(
            (tile_tokens.mean(dim=2), tile_tokens.amax(dim=2)),
            dim=-1,
        )
        summary_tokens = self.summary_encoder(summary)
        relative_players = player_embeddings.view(
            1,
            V4_PLAYER_COUNT,
            -1,
        ).expand(batch, V4_PLAYER_COUNT, -1)
        return self.output(
            torch.cat(
                (
                    pooled,
                    summary_tokens,
                    relative_players,
                    discard_profiles,
                    meld_profiles,
                    ready_embeddings,
                ),
                dim=-1,
            )
        )


class DiscardHistoryEncoder(nn.Module):
    def __init__(self, config: V4ActorConfig):
        super().__init__()
        input_dim = (
            config.tile_embedding_dim
            + config.player_embedding_dim
            + 2
        )
        self.global_encoder = nn.GRU(
            input_dim,
            config.discard_hidden_dim,
            batch_first=True,
        )
        self.player_encoder = nn.GRU(
            input_dim,
            config.player_discard_hidden_dim,
            batch_first=True,
        )

    @staticmethod
    def _last_valid(outputs: torch.Tensor, lengths: torch.Tensor):
        indices = (lengths - 1).clamp_min(0)
        gathered = torch.gather(
            outputs,
            1,
            indices.view(-1, 1, 1).expand(-1, 1, outputs.shape[-1]),
        ).squeeze(1)
        return gathered * (lengths > 0).unsqueeze(-1).to(outputs.dtype)

    def forward(
        self,
        batch: V4TensorBatch,
        tile_embedding: nn.Embedding,
        player_embedding: nn.Embedding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(
            MAX_DISCARD_EVENTS,
            device=batch.discard_tiles.device,
            dtype=batch.discard_called.dtype,
        ).view(1, MAX_DISCARD_EVENTS, 1)
        positions = positions / max(MAX_DISCARD_EVENTS - 1, 1)
        inputs = torch.cat(
            (
                tile_embedding(batch.discard_tiles),
                player_embedding(batch.discard_players),
                batch.discard_called.unsqueeze(-1),
                positions.expand(batch.batch_size, -1, -1),
            ),
            dim=-1,
        )
        inputs = inputs * batch.discard_valid.unsqueeze(-1).to(inputs.dtype)
        global_outputs, _ = self.global_encoder(inputs)
        global_lengths = batch.discard_valid.sum(dim=1)
        global_summary = self._last_valid(global_outputs, global_lengths)

        player_ids = torch.arange(
            V4_PLAYER_COUNT,
            device=batch.discard_players.device,
        ).view(1, V4_PLAYER_COUNT, 1)
        grouped_valid = (
            batch.discard_valid.unsqueeze(1)
            & (batch.discard_players.unsqueeze(1) == player_ids)
        )
        original_positions = torch.arange(
            MAX_DISCARD_EVENTS,
            device=batch.discard_players.device,
        ).view(1, 1, MAX_DISCARD_EVENTS)
        sort_keys = torch.where(
            grouped_valid,
            original_positions,
            original_positions + MAX_DISCARD_EVENTS,
        )
        order = sort_keys.argsort(dim=2)
        grouped = inputs.unsqueeze(1).expand(-1, V4_PLAYER_COUNT, -1, -1)
        grouped = torch.gather(
            grouped,
            2,
            order.unsqueeze(-1).expand(-1, -1, -1, inputs.shape[-1]),
        )
        grouped = grouped.reshape(
            batch.batch_size * V4_PLAYER_COUNT,
            MAX_DISCARD_EVENTS,
            inputs.shape[-1],
        )
        player_outputs, _ = self.player_encoder(grouped)
        player_lengths = grouped_valid.sum(dim=2).reshape(-1)
        player_summaries = self._last_valid(
            player_outputs,
            player_lengths,
        ).reshape(batch.batch_size, V4_PLAYER_COUNT, -1)
        return global_summary, player_summaries


class MeldHistoryEncoder(nn.Module):
    def __init__(self, config: V4ActorConfig):
        super().__init__()
        input_dim = (
            config.tile_embedding_dim
            + 2 * config.player_embedding_dim
            + config.meld_type_embedding_dim
        )
        self.event_encoder = _mlp(
            input_dim,
            config.meld_event_hidden_dim,
            config.meld_event_hidden_dim,
            config.dropout,
        )

    def forward(
        self,
        batch: V4TensorBatch,
        tile_embedding: nn.Embedding,
        player_embedding: nn.Embedding,
        meld_type_embedding: nn.Embedding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        events = self.event_encoder(torch.cat(
            (
                tile_embedding(batch.meld_tiles),
                player_embedding(batch.meld_owners),
                player_embedding(batch.meld_sources),
                meld_type_embedding(batch.meld_types),
            ),
            dim=-1,
        ))
        valid = batch.meld_valid.unsqueeze(-1).to(events.dtype)
        global_summary = (events * valid).sum(dim=1) / valid.sum(
            dim=1
        ).clamp_min(1.0)
        owner_ids = torch.arange(
            V4_PLAYER_COUNT,
            device=batch.meld_owners.device,
        ).view(1, V4_PLAYER_COUNT, 1)
        owner_mask = (
            batch.meld_valid.unsqueeze(1)
            & (batch.meld_owners.unsqueeze(1) == owner_ids)
        ).unsqueeze(-1).to(events.dtype)
        profiles = (
            events.unsqueeze(1) * owner_mask
        ).sum(dim=2) / owner_mask.sum(dim=2).clamp_min(1.0)
        return global_summary, profiles


class MaskedAttentionPool(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.score = nn.Linear(input_dim, 1)

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if tuple(mask.shape) != tuple(values.shape[:-1]):
            raise ValueError("attention mask does not match values")
        scores = self.score(values).squeeze(-1)
        scores = scores.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(scores, dim=-1) * mask.to(values.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.sum(values * weights.unsqueeze(-1), dim=-2)


class ActionFamilyScorer(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4 * action_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        state = state.unsqueeze(1).expand_as(action)
        interaction = torch.cat(
            (state, action, state * action, torch.abs(state - action)),
            dim=-1,
        )
        return self.network(interaction).squeeze(-1)


class KanRelativeAdapter(nn.Module):
    """Score each kan as a delta from the best legal non-kan action."""

    def __init__(self, action_dim: int, config: V4ActorConfig):
        super().__init__()
        if config.kan_adapter_feature_hidden_dim <= 0:
            raise ValueError("kan adapter feature dimension must be positive")
        if config.kan_adapter_hidden_dim < 2:
            raise ValueError("kan adapter hidden dimension must be at least two")
        self.feature_encoder = _mlp(
            KAN_ADAPTER_FEATURE_DIM,
            config.kan_adapter_feature_hidden_dim,
            config.kan_adapter_feature_hidden_dim,
            config.dropout,
        )
        input_dim = (
            4 * action_dim
            + config.kan_adapter_feature_hidden_dim
        )
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.kan_adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(
                config.kan_adapter_hidden_dim,
                config.kan_adapter_hidden_dim // 2,
            ),
            nn.GELU(),
            nn.Linear(config.kan_adapter_hidden_dim // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(
            self.network[-1].bias,
            config.kan_adapter_initial_delta,
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        state = state.unsqueeze(1).expand_as(action)
        interaction = torch.cat(
            (
                state,
                action,
                state * action,
                torch.abs(state - action),
                self.feature_encoder(features.to(dtype=state.dtype)),
            ),
            dim=-1,
        )
        return self.network(interaction).squeeze(-1)


def compute_discard_relative_features(
    batch: V4TensorBatch,
    base_logits: torch.Tensor,
    base_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 28 explicit high-resolution & cross-candidate relative discard features.

    Active only on min-shanten legal discards when min_shanten in {0, 1} and no Hu is legal.
    Returns:
        features: (B, 27, 28) float32 tensor, zeroed outside active discards.
        active:   (B, 27) bool tensor indicating active discards.
    """
    device = base_logits.device
    dtype = base_logits.dtype
    batch_size = base_logits.shape[0]

    legal_hu = batch.action_legal & (
        (batch.action_type == V4_TSUMO_TYPE)
        | (batch.action_type == V4_RON_TYPE)
    )
    has_hu = legal_hu.any(dim=1, keepdim=True)  # (B, 1)

    legal_d = (
        base_valid[:, :TILE_TYPE_COUNT]
        & (batch.action_type[:, :TILE_TYPE_COUNT] == V4_DISCARD_TYPE)
    )  # (B, 27)

    summary = batch.discard_post_hand_summary.to(dtype=dtype)  # (B, 27, 34)
    tiles = batch.discard_post_hand_tiles.to(dtype=dtype)      # (B, 27, 27, 21)

    route_prog = summary[:, :, 1:4]          # normal, 7-pairs, all-triplets
    best_prog = route_prog.amax(dim=-1)      # (B, 27)
    shanten = torch.round(8.0 - 9.0 * best_prog)
    min_sh = shanten.masked_fill(~legal_d, 99.0).amin(dim=1, keepdim=True)  # (B, 1)

    active = (
        legal_d
        & ~has_hu
        & (shanten == min_sh)
        & ((min_sh == 0.0) | (min_sh == 1.0))
    )
    has_active = active.any(dim=1, keepdim=True)  # (B, 1)

    is_tenpai = (min_sh == 0.0).expand(-1, TILE_TYPE_COUNT) & active
    is_sh1 = (min_sh == 1.0).expand(-1, TILE_TYPE_COUNT) & active

    # Exact live wait counts and shape wait counts
    live_kinds = (summary[:, :, 31] * 27.0).clamp_min(0.0)
    live_copies = (summary[:, :, 32] * 108.0).clamp_min(0.0)
    shape_kinds = tiles[:, :, :, 9].sum(dim=-1).clamp_min(0.0)

    # Exact effective draw copies across routes achieving best_prog
    route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)  # (B, 27, 3)
    route_eff_by_tile = tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).to(dtype)  # (B, 27, 27, 3)
    eff_copies = (route_eff_by_tile.amax(dim=-1).sum(dim=-1) * 4.0).clamp_min(0.0)  # (B, 27)

    def _active_max(vals: torch.Tensor) -> torch.Tensor:
        masked = vals.masked_fill(~active, -1.0e9)
        m = masked.amax(dim=1, keepdim=True)
        return torch.where(has_active, m, torch.zeros_like(m))

    max_live = _active_max(live_copies).clamp_min(0.0)
    max_eff = _active_max(eff_copies).clamp_min(0.0)

    log_live = torch.log1p(live_copies) / torch.log1p(torch.tensor(12.0, device=device, dtype=dtype))
    live_scaled = (live_copies / 8.0).clamp(max=2.0)
    live_gap = ((live_copies - max_live) / 8.0).clamp(min=-2.0, max=0.0)
    live_ratio = torch.where(
        is_tenpai,
        live_copies / max_live.clamp_min(1.0),
        torch.zeros_like(live_copies),
    )
    is_dead_wait = (is_tenpai & (live_copies < 0.5)).to(dtype)
    depleted_kinds = torch.where(
        is_tenpai,
        ((shape_kinds - live_kinds) / 4.0).clamp(min=0.0, max=2.0),
        torch.zeros_like(shape_kinds),
    )
    wait_survival = torch.where(
        is_tenpai,
        (live_copies / (4.0 * shape_kinds).clamp_min(1.0)).clamp(min=0.0, max=1.0),
        torch.zeros_like(live_copies),
    )

    log_eff = torch.log1p(eff_copies) / torch.log1p(torch.tensor(24.0, device=device, dtype=dtype))
    eff_gap = ((eff_copies - max_eff) / 12.0).clamp(min=-2.0, max=0.0)
    eff_ratio = eff_copies / max_eff.clamp_min(1.0)

    # Fan & big-hand route protection
    live_wait_mask = (tiles[:, :, :, 10] > 0.5).to(dtype)
    max_wait_fan = (tiles[:, :, :, 18] * live_wait_mask).amax(dim=-1)  # normalized / 9.0
    max_wait_fan = torch.where(is_tenpai, max_wait_fan, torch.zeros_like(max_wait_fan))
    best_max_fan = _active_max(max_wait_fan).clamp_min(0.0)
    max_fan_gap = torch.where(
        is_tenpai,
        (max_wait_fan - best_max_fan).clamp(min=-1.0, max=0.0),
        torch.zeros_like(max_wait_fan),
    )
    lose_fan_flag = (is_tenpai & (max_wait_fan < best_max_fan - 1e-4)).to(dtype)

    # Expected live-wait Hu points: sum_t((base_hu/45)*45 * (rem/4)*4) / 20 = sum_t(f19*f20) * 9.0
    exp_hu_scaled = ((tiles[:, :, :, 19] * tiles[:, :, :, 20]).sum(dim=-1) * 9.0)
    exp_hu_scaled = torch.where(is_tenpai, exp_hu_scaled, torch.zeros_like(exp_hu_scaled))
    best_exp_hu = _active_max(exp_hu_scaled).clamp_min(0.0)
    exp_hu_gap = torch.where(
        is_tenpai,
        (exp_hu_scaled - best_exp_hu).clamp(min=-3.0, max=0.0),
        torch.zeros_like(exp_hu_scaled),
    )
    exp_hu_clamped = exp_hu_scaled.clamp(max=4.0)

    # Big-hand route progress (7-pairs, all-triplets, wan/tong/tiao flush)
    big_routes = torch.stack(
        (
            summary[:, :, 2],
            summary[:, :, 3],
            summary[:, :, 10],
            summary[:, :, 16],
            summary[:, :, 22],
        ),
        dim=-1,
    )
    best_big_route = big_routes.amax(dim=-1)  # (B, 27)
    max_big_route = _active_max(best_big_route)
    big_route_gap = (best_big_route - max_big_route).clamp(min=-1.0, max=0.0)

    # Guiyang fixed chicken & first-chongfeng status
    tile_ids = torch.arange(TILE_TYPE_COUNT, device=device).view(1, TILE_TYPE_COUNT)
    is_1s = (tile_ids == 18).to(dtype).expand(batch_size, -1)
    is_8p = (tile_ids == 16).to(dtype).expand(batch_size, -1)
    player_tiles = batch.player_tiles.to(dtype=dtype)  # (B, 4, 27, 4)
    ever_discarded = (player_tiles[:, :, :, 0] + player_tiles[:, :, :, 1]).sum(dim=1)  # (B, 27)
    first_1s_open = (ever_discarded[:, 18:19] < 0.01).to(dtype)  # (B, 1)
    first_8p_open = (ever_discarded[:, 16:17] < 0.01).to(dtype)  # (B, 1)
    is_first_cf_1s = is_1s * first_1s_open
    is_first_cf_8p = is_8p * first_8p_open

    # Defense safety & table pressure
    visible_ratio = batch.hand_tiles[:, :, 1].to(dtype=dtype)  # (B, 27)
    opp_river_pres = (
        ((player_tiles[:, 1:, :, 0] + player_tiles[:, 1:, :, 1]) > 0.01)
        .to(dtype)
        .sum(dim=1)
        / 3.0
    )  # (B, 27)
    any_opp_ready = (batch.ready_kinds[:, 1:] > 0).any(dim=1, keepdim=True).to(dtype).expand(-1, TILE_TYPE_COUNT)
    max_opp_melds = batch.player_summary[:, 1:, 8].to(dtype=dtype).amax(dim=1, keepdim=True).expand(-1, TILE_TYPE_COUNT)
    wall_rem = batch.context[:, 0:1].to(dtype=dtype).expand(-1, TILE_TYPE_COUNT)

    # Base actor logit gap across active min-shanten discards
    safe_base = torch.where(
        active & torch.isfinite(base_logits[:, :TILE_TYPE_COUNT]),
        base_logits[:, :TILE_TYPE_COUNT].detach(),
        torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=dtype),
    )
    max_base = _active_max(safe_base)
    base_logit_gap = ((safe_base - max_base) / 4.0).clamp(min=-3.0, max=0.0)

    feats = torch.stack(
        (
            is_tenpai.to(dtype),
            is_sh1.to(dtype),
            log_live,
            live_scaled,
            live_gap,
            live_ratio,
            is_dead_wait,
            depleted_kinds,
            wait_survival,
            log_eff,
            eff_gap,
            eff_ratio,
            max_wait_fan,
            max_fan_gap,
            lose_fan_flag,
            exp_hu_clamped,
            exp_hu_gap,
            big_route_gap,
            is_1s,
            is_8p,
            is_first_cf_1s,
            is_first_cf_8p,
            visible_ratio,
            opp_river_pres,
            any_opp_ready,
            max_opp_melds,
            wall_rem,
            base_logit_gap,
        ),
        dim=-1,
    )
    feats = feats * active.unsqueeze(-1).to(dtype)
    return feats, active


class DiscardRelativeAdapter(nn.Module):
    """Zero-initialized residual adapter on min-shanten sh<=1 discard logits."""

    def __init__(self, action_dim: int, config: V4ActorConfig):
        super().__init__()
        self.context_dim = int(config.discard_adapter_context_dim)
        hidden = int(config.discard_adapter_hidden_dim)
        if hidden < 4:
            raise ValueError("discard adapter hidden dimension must be at least 4")
        if self.context_dim < 0:
            raise ValueError("discard adapter context dimension must be non-negative")

        if self.context_dim > 0:
            self.state_proj = nn.Sequential(
                nn.Linear(action_dim, self.context_dim),
                nn.LayerNorm(self.context_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.action_proj = nn.Sequential(
                nn.Linear(action_dim, self.context_dim),
                nn.LayerNorm(self.context_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            input_dim = DISCARD_ADAPTER_FEATURE_DIM + 2 * self.context_dim
        else:
            self.state_proj = None
            self.action_proj = None
            input_dim = DISCARD_ADAPTER_FEATURE_DIM

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_from_features(
        self,
        explicit_features: torch.Tensor,
        action_state: torch.Tensor | None = None,
        discard_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.context_dim > 0:
            if action_state is None or discard_actions is None:
                raise ValueError("context-enabled discard adapter requires state and action tensors")
            s_ctx = self.state_proj(action_state).unsqueeze(1).expand(-1, explicit_features.shape[1], -1)
            a_ctx = self.action_proj(discard_actions)
            x = torch.cat((explicit_features, s_ctx, a_ctx), dim=-1)
        else:
            x = explicit_features
        return self.network(x).squeeze(-1)

    def forward(
        self,
        batch: V4TensorBatch,
        base_logits: torch.Tensor,
        base_valid: torch.Tensor,
        action_state: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        explicit, active = compute_discard_relative_features(batch, base_logits, base_valid)
        if not active.any():
            return torch.zeros(
                (base_logits.shape[0], TILE_TYPE_COUNT),
                device=base_logits.device,
                dtype=base_logits.dtype,
            ), active
        delta = self.forward_from_features(
            explicit,
            action_state=action_state.detach(),
            discard_actions=actions[:, :TILE_TYPE_COUNT].detach(),
        )
        return delta, active


def compute_chongfeng_relative_features(
    batch: V4TensorBatch,
    cur_logits: torch.Tensor,
    base_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 20 explicit features for Chongfeng-eligible fixed chickens (8p=16, 1s=18).

    Returns:
        features: (B, 2, 20) float32 tensor for slots [0 -> 8p(16), 1 -> 1s(18)].
        active:   (B, 2) bool tensor indicating Chongfeng-eligible discard choices with a non-CF alternative.
    """
    device = cur_logits.device
    dtype = cur_logits.dtype
    batch_size = cur_logits.shape[0]
    cf_tiles = torch.tensor((16, 18), device=device, dtype=torch.long)

    legal_hu = batch.action_legal & (
        (batch.action_type == V4_TSUMO_TYPE)
        | (batch.action_type == V4_RON_TYPE)
    )
    has_hu = legal_hu.any(dim=1, keepdim=True)  # (B, 1)

    legal_d = (
        base_valid[:, :TILE_TYPE_COUNT]
        & (batch.action_type[:, :TILE_TYPE_COUNT] == V4_DISCARD_TYPE)
    )  # (B, 27)

    # Opening discard flag: V4_PROGRESS_NAMES[5] == "self_has_discarded"
    is_opening = (batch.progress[:, 5:6].to(dtype=dtype) < 0.5)  # (B, 1)

    player_tiles = batch.player_tiles.to(dtype=dtype)  # (B, 4, 27, 4)
    ever_discarded = (player_tiles[:, :, :, 0] + player_tiles[:, :, :, 1]).sum(dim=1)  # (B, 27)
    cf_ever = ever_discarded[:, cf_tiles]  # (B, 2)
    is_global_first = cf_ever < 0.01  # (B, 2)
    is_opening_follow = (~is_global_first) & is_opening  # (B, 2)

    cf_legal = legal_d[:, cf_tiles]  # (B, 2)
    cf_eligible = cf_legal & (~has_hu) & (is_global_first | is_opening_follow)  # (B, 2)

    # Non-Chongfeng legal discards
    is_cf_slot_mask = torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool)
    is_cf_slot_mask[:, 16] = cf_eligible[:, 0]
    is_cf_slot_mask[:, 18] = cf_eligible[:, 1]
    non_cf_legal = legal_d & (~is_cf_slot_mask)
    has_non_cf = non_cf_legal.any(dim=1, keepdim=True)  # (B, 1)

    active = cf_eligible & has_non_cf  # (B, 2)
    if not active.any():
        return (
            torch.zeros((batch_size, 2, CHONGFENG_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            active,
        )

    # Best non-CF legal discard index & logit
    disc_logits = cur_logits[:, :TILE_TYPE_COUNT].detach()
    safe_non_cf_logits = torch.where(
        non_cf_legal & torch.isfinite(disc_logits),
        disc_logits,
        torch.full((batch_size, TILE_TYPE_COUNT), -1.0e9, device=device, dtype=dtype),
    )
    keep_logit, keep_idx = safe_non_cf_logits.max(dim=1)  # (B,), (B,)
    keep_logit = torch.where(has_non_cf.squeeze(1), keep_logit, torch.zeros_like(keep_logit))

    # Post-discard shanten, effective draws, and big-route progress for all 27 discards
    summary = batch.discard_post_hand_summary.to(dtype=dtype)  # (B, 27, 33)
    tiles = batch.discard_post_hand_tiles.to(dtype=dtype)      # (B, 27, 27, 21)

    route_prog = summary[:, :, 1:4]
    best_prog = route_prog.amax(dim=-1)  # (B, 27)
    shanten = torch.round(8.0 - 9.0 * best_prog)
    min_sh_all = shanten.masked_fill(~legal_d, 99.0).amin(dim=1, keepdim=True)  # (B, 1)
    min_sh_all = torch.where(legal_d.any(dim=1, keepdim=True), min_sh_all, torch.full_like(min_sh_all, 8.0))

    route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)
    eff_copies = (
        (tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).to(dtype))
        .amax(dim=-1)
        .sum(dim=-1)
        * 4.0
    ).clamp_min(0.0)  # (B, 27)

    big_routes = torch.stack(
        (
            summary[:, :, 2],
            summary[:, :, 3],
            summary[:, :, 10],
            summary[:, :, 16],
            summary[:, :, 22],
        ),
        dim=-1,
    ).amax(dim=-1)  # (B, 27)

    row_arange = torch.arange(batch_size, device=device)
    keep_sh = shanten[row_arange, keep_idx].unsqueeze(1)        # (B, 1)
    keep_eff = eff_copies[row_arange, keep_idx].unsqueeze(1)    # (B, 1)
    keep_big = big_routes[row_arange, keep_idx].unsqueeze(1)    # (B, 1)

    cf_sh = shanten[:, cf_tiles]        # (B, 2)
    cf_eff = eff_copies[:, cf_tiles]    # (B, 2)
    cf_big = big_routes[:, cf_tiles]    # (B, 2)

    # Hand copies & visible counts for [8p, 1s]
    cf_copies = torch.round(batch.hand_tiles[:, cf_tiles, 0].to(dtype=dtype) * 4.0)  # (B, 2)
    cf_visible = batch.hand_tiles[:, cf_tiles, 1].to(dtype=dtype)                    # (B, 2)

    # Context scalars expanded to (B, 2)
    wall_rem = batch.context[:, 0:1].to(dtype=dtype).expand(-1, 2)
    self_discards = batch.player_summary[:, 0, 7:8].to(dtype=dtype).expand(-1, 2)
    min_sh_2 = min_sh_all.expand(-1, 2)

    cf_logits = torch.where(
        active & torch.isfinite(disc_logits[:, cf_tiles]),
        disc_logits[:, cf_tiles],
        torch.zeros((batch_size, 2), device=device, dtype=dtype),
    )
    margin = ((cf_logits - keep_logit.unsqueeze(1)) / 4.0).clamp(min=-3.0, max=3.0)

    is_1s = torch.tensor((0.0, 1.0), device=device, dtype=dtype).view(1, 2).expand(batch_size, -1)
    feats = torch.stack(
        (
            is_1s,
            is_global_first.to(dtype),
            is_opening_follow.to(dtype),
            (cf_copies == 1.0).to(dtype),
            (cf_copies == 2.0).to(dtype),
            (cf_copies >= 3.0).to(dtype),
            ((8.0 - min_sh_2) / 9.0).clamp(min=0.0, max=1.0),
            (min_sh_2 == 0.0).to(dtype),
            (min_sh_2 == 1.0).to(dtype),
            (min_sh_2 == 2.0).to(dtype),
            (min_sh_2 >= 3.0).to(dtype),
            ((cf_sh - keep_sh) / 2.0).clamp(min=-1.0, max=2.0),
            (cf_sh <= keep_sh).to(dtype),
            (cf_eff / 24.0).clamp(max=2.0),
            ((cf_eff - keep_eff) / 12.0).clamp(min=-2.0, max=2.0),
            (cf_big - keep_big).clamp(min=-1.0, max=1.0),
            cf_visible,
            wall_rem,
            self_discards,
            margin,
        ),
        dim=-1,
    )
    feats = feats * active.unsqueeze(-1).to(dtype)
    return feats, active


class ChongfengRelativeAdapter(nn.Module):
    """Zero-initialized residual adapter on Chongfeng-eligible fixed chicken (8p/1s) logits."""

    def __init__(self, config: V4ActorConfig):
        super().__init__()
        hidden = int(config.chongfeng_adapter_hidden_dim)
        if hidden < 4:
            raise ValueError("chongfeng adapter hidden dimension must be at least 4")
        self.network = nn.Sequential(
            nn.Linear(CHONGFENG_ADAPTER_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_from_features(self, explicit_features: torch.Tensor) -> torch.Tensor:
        return self.network(explicit_features).squeeze(-1)

    def forward(
        self,
        batch: V4TensorBatch,
        cur_logits: torch.Tensor,
        base_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        explicit, active = compute_chongfeng_relative_features(batch, cur_logits, base_valid)
        if not active.any():
            return torch.zeros((cur_logits.shape[0], 2), device=cur_logits.device, dtype=cur_logits.dtype), active
        return self.forward_from_features(explicit), active


def compute_defense_relative_features(
    batch: V4TensorBatch,
    cur_logits: torch.Tensor,
    base_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 31 explicit public-safety vs efficiency-preservation features for threat discards.

    Unidirectional non-negative safe tie-breaking guardrails (backed by 340k-game replay):
      - Active ONLY when no Hu is legal, public threat exists, orig_sh <= 1, and orig is NOT a fixed chicken (8p/1s)
      - Candidate tile t is strictly an alternative (t != orig_idx), so d[orig] == 0.0 ALWAYS
      - NEVER worsen shanten (sh <= orig_sh), NEVER discard fixed chickens (8p/1s),
        NEVER worsen big-hand route progress, NEVER lose effective draws (eff >= orig_eff),
        and at tenpai (sh == 0) NEVER lose live waits or max wait Hu value
      - Candidate must be strictly safer than orig (orig_danger - danger >= 1.5)

    Returns:
        features: (B, 27, 31) float32 tensor
        active:   (B, 27) bool tensor (strictly safer zero-cost alternatives only)
    """
    device = cur_logits.device
    dtype = cur_logits.dtype
    batch_size = cur_logits.shape[0]

    legal_hu = batch.action_legal & (
        (batch.action_type == V4_TSUMO_TYPE)
        | (batch.action_type == V4_RON_TYPE)
    )
    has_hu = legal_hu.any(dim=1)  # (B,)

    legal_d = (
        base_valid[:, :TILE_TYPE_COUNT]
        & (batch.action_type[:, :TILE_TYPE_COUNT] == V4_DISCARD_TYPE)
    )  # (B, 27)

    # Opponent threat signals (relative seats 1, 2, 3)
    is_hot = batch.hot_discard_player == 0  # (B,)
    opp_ready_mask = (batch.ready_kinds[:, 1:4] != 0) | (batch.player_summary[:, 1:4, 10] > 0.5)  # (B, 3)
    opp_bean_mask = batch.player_summary[:, 1:4, 4:7].sum(dim=-1) > 0.01  # (B, 3)
    opp_melds = torch.round(batch.player_summary[:, 1:4, 8].to(dtype=dtype) * 4.0)  # (B, 3)
    opp_meld2_mask = opp_melds >= 1.5  # (B, 3)
    opp_threat_mask = opp_ready_mask | opp_bean_mask | opp_meld2_mask  # (B, 3)

    has_opp_ready = opp_ready_mask.any(dim=1)  # (B,)
    has_opp_bean = opp_bean_mask.any(dim=1)  # (B,)
    has_opp_meld2 = opp_meld2_mask.any(dim=1)  # (B,)
    any_threat = is_hot | has_opp_ready | has_opp_bean | has_opp_meld2  # (B,)

    row_active_pre = any_threat & (~has_hu) & (legal_d.sum(dim=1) >= 2)
    if not row_active_pre.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, DEFENSE_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool),
        )

    # Pre-defense argmax discard & post-hand shanten / efficiency / live waits / hu value
    disc_logits = cur_logits[:, :TILE_TYPE_COUNT].detach()
    safe_disc_logits = torch.where(
        legal_d & torch.isfinite(disc_logits),
        disc_logits,
        torch.full((batch_size, TILE_TYPE_COUNT), -1.0e9, device=device, dtype=dtype),
    )
    best_logit, orig_idx = safe_disc_logits.max(dim=1)  # (B,), (B,)

    summary = batch.discard_post_hand_summary.to(dtype=dtype)  # (B, 27, 33)
    tiles = batch.discard_post_hand_tiles.to(dtype=dtype)      # (B, 27, 27, 21)

    route_prog = summary[:, :, 1:4]
    best_prog = route_prog.amax(dim=-1)  # (B, 27)
    shanten = torch.round(8.0 - 9.0 * best_prog)  # (B, 27)

    row_arange = torch.arange(batch_size, device=device)
    orig_sh = shanten[row_arange, orig_idx].unsqueeze(1)  # (B, 1)
    orig_is_chicken = (orig_idx == 16) | (orig_idx == 18)  # (B,)

    # Only act at sh <= 1 and when orig is not a fixed chicken (preserve ChongfengAdapter)
    row_ok = row_active_pre & (orig_sh.squeeze(1) <= 1.1) & (~orig_is_chicken)

    is_fixed_chicken = torch.zeros((1, TILE_TYPE_COUNT), device=device, dtype=torch.bool)
    is_fixed_chicken[:, 16] = True
    is_fixed_chicken[:, 18] = True
    is_orig_mask = torch.arange(TILE_TYPE_COUNT, device=device).unsqueeze(0) == orig_idx.unsqueeze(1)

    eligible_pre = row_ok.unsqueeze(1) & legal_d & (shanten <= orig_sh + 0.1) & (~is_fixed_chicken) & (~is_orig_mask)
    if not eligible_pre.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, DEFENSE_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool),
        )

    route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)
    eff_copies = (
        (tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).to(dtype))
        .amax(dim=-1)
        .sum(dim=-1)
        * 4.0
    ).clamp_min(0.0)  # (B, 27)
    live_wait = (summary[:, :, 32] * 108.0).clamp_min(0.0)  # (B, 27)
    max_wait_hu = (
        (tiles[:, :, :, 19] * (tiles[:, :, :, 10] > 0.5).to(dtype))
        .amax(dim=-1)
        * 45.0
    )  # (B, 27)
    big_routes = torch.stack(
        (
            summary[:, :, 2],
            summary[:, :, 3],
            summary[:, :, 10],
            summary[:, :, 16],
            summary[:, :, 22],
        ),
        dim=-1,
    ).amax(dim=-1)  # (B, 27)

    orig_eff = eff_copies[row_arange, orig_idx].unsqueeze(1)       # (B, 1)
    orig_lw = live_wait[row_arange, orig_idx].unsqueeze(1)         # (B, 1)
    orig_wait_hu = max_wait_hu[row_arange, orig_idx].unsqueeze(1)  # (B, 1)
    orig_big = big_routes[row_arange, orig_idx].unsqueeze(1)       # (B, 1)

    # Zero-efficiency-loss, big-hand-preserving, tenpai-wait-preserving hard guardrails
    zero_cost_ok = (
        (eff_copies >= orig_eff - 0.5)
        & (big_routes >= orig_big - 0.05)
        & ((orig_sh >= 0.5) | ((live_wait >= orig_lw - 0.5) & (max_wait_hu >= orig_wait_hu - 0.5)))
    )
    eligible_zero_cost = eligible_pre & zero_cost_ok
    if not eligible_zero_cost.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, DEFENSE_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool),
        )

    # Public table visible counts (exclude self concealed hand)
    concealed = torch.round(batch.hand_tiles[:, :, 0].to(dtype=dtype) * 4.0)  # (B, 27)
    all_vis = torch.round(batch.hand_tiles[:, :, 1].to(dtype=dtype) * 4.0)    # (B, 27)
    table_vis = (all_vis - concealed).clamp(min=0.0, max=3.0)                 # (B, 27)

    # Opponent river genbutsu (safe against threatening / ready opponents)
    opp_river = batch.player_tiles[:, 1:4, :, 0] > 0.01  # (B, 3, 27) bool
    has_any_opp_threat = opp_threat_mask.any(dim=1, keepdim=True)  # (B, 1)
    genb_all_threat = has_any_opp_threat & (
        opp_river | (~opp_threat_mask.unsqueeze(-1))
    ).all(dim=1)  # (B, 27)
    genb_any_threat = (opp_river & opp_threat_mask.unsqueeze(-1)).any(dim=1)  # (B, 27)
    genb_all_ready = has_opp_ready.unsqueeze(1) & (
        opp_river | (~opp_ready_mask.unsqueeze(-1))
    ).all(dim=1)  # (B, 27)

    # Recent 4 discards in chronological river
    dc = batch.discard_valid.sum(dim=1, keepdim=True)  # (B, 1)
    pos = torch.arange(MAX_DISCARD_EVENTS, device=device).unsqueeze(0)  # (1, 72)
    recent_mask = batch.discard_valid & (pos >= (dc - 4))  # (B, 72)
    recent_pass = torch.zeros((batch_size, TILE_TYPE_COUNT + 1), device=device, dtype=dtype)
    recent_tiles = batch.discard_tiles.clamp(min=0, max=TILE_TYPE_COUNT)
    recent_pass.scatter_add_(1, recent_tiles, recent_mask.to(dtype))
    recent_pass_bool = recent_pass[:, :TILE_TYPE_COUNT] > 0.5  # (B, 27)

    # Suji against threatening opponents' rivers (t-3 or t+3 in same suit)
    threat_river_any = (opp_river & opp_threat_mask.unsqueeze(-1)).any(dim=1).view(batch_size, 3, 9)
    suji_39 = torch.zeros((batch_size, 3, 9), device=device, dtype=torch.bool)
    suji_39[:, :, 3:] |= threat_river_any[:, :, :-3]
    suji_39[:, :, :-3] |= threat_river_any[:, :, 3:]
    suji_threat = suji_39.view(batch_size, TILE_TYPE_COUNT)

    # Kabe (adjacent tile t-1 or t+1 has >= 3 visible copies)
    vis_39 = all_vis.view(batch_size, 3, 9) >= 2.5
    kabe_39 = torch.zeros((batch_size, 3, 9), device=device, dtype=torch.bool)
    kabe_39[:, :, 1:] |= vis_39[:, :, :-1]
    kabe_39[:, :, :-1] |= vis_39[:, :, 1:]
    kabe = kabe_39.view(batch_size, TILE_TYPE_COUNT)

    # Single-suit >=2 meld flush pressure
    opp_meld_tiles = (batch.player_tiles[:, 1:4, :, 2] > 0.01).view(batch_size, 3, 3, 9).any(dim=-1)  # (B, 3, 3)
    single_suit_meld2 = opp_meld2_mask & (opp_meld_tiles.sum(dim=-1) == 1)  # (B, 3)
    flush_suit_mask = (opp_meld_tiles & single_suit_meld2.unsqueeze(-1)).any(dim=1)  # (B, 3)
    in_opp_flush2 = flush_suit_mask.unsqueeze(-1).expand(-1, -1, 9).reshape(batch_size, TILE_TYPE_COUNT)

    # Rank structure (terminal 1/9 vs 2/8 vs middle 3..7)
    ranks = (torch.arange(TILE_TYPE_COUNT, device=device) % 9).view(1, TILE_TYPE_COUNT)
    is_middle = ((ranks >= 2) & (ranks <= 6)).expand(batch_size, -1)
    is_terminal = ((ranks == 0) | (ranks == 8)).expand(batch_size, -1)
    is_two_eight = ((ranks == 1) | (ranks == 7)).expand(batch_size, -1)

    is_live0 = table_vis < 0.5
    is_vis1 = (table_vis >= 0.5) & (table_vis < 1.5)
    is_vis2p = table_vis >= 1.5

    # Composite public danger score & strict safety improvement vs orig
    danger = (
        3.5 * is_live0.to(dtype)
        + 1.5 * is_vis1.to(dtype)
        + 0.5 * ((table_vis >= 1.5) & (table_vis < 2.5)).to(dtype)
        + 1.0 * is_middle.to(dtype)
        + 0.4 * is_two_eight.to(dtype)
        + 2.5 * in_opp_flush2.to(dtype)
        - 4.0 * genb_all_threat.to(dtype)
        - 1.2 * (genb_any_threat & (~genb_all_threat)).to(dtype)
        - 3.0 * genb_all_ready.to(dtype)
        - 2.0 * recent_pass_bool.to(dtype)
        - 0.6 * suji_threat.to(dtype)
        - 0.5 * kabe.to(dtype)
    )
    orig_danger = danger[row_arange, orig_idx].unsqueeze(1)  # (B, 1)
    danger_drop = (orig_danger - danger).clamp(min=0.0, max=15.0)  # (B, 27)

    # Strictly safer zero-cost alternatives ONLY (d[orig] == 0.0, d[excluded] == 0.0)
    active = eligible_zero_cost & (orig_danger - danger >= 1.49)
    if not active.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, DEFENSE_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            active,
        )

    min_danger = danger.masked_fill(~active, 1.0e9).amin(dim=1, keepdim=True)
    min_danger = torch.where(active.any(dim=1, keepdim=True), min_danger, torch.zeros_like(min_danger))
    danger_minus_min = ((danger - min_danger) / 5.0).clamp(min=0.0, max=3.0)

    orig_table_vis = table_vis[row_arange, orig_idx].unsqueeze(1).expand(-1, TILE_TYPE_COUNT)
    orig_is_live0 = (orig_table_vis < 0.5).to(dtype)

    # Situation scalars expanded to (B, 27)
    wall_rem = batch.context[:, 0:1].to(dtype=dtype).expand(-1, TILE_TYPE_COUNT)
    max_opp_melds = (opp_melds.amax(dim=1, keepdim=True) / 4.0).expand(-1, TILE_TYPE_COUNT)
    is_hot_27 = is_hot.to(dtype).unsqueeze(1).expand(-1, TILE_TYPE_COUNT)
    has_ready_27 = has_opp_ready.to(dtype).unsqueeze(1).expand(-1, TILE_TYPE_COUNT)
    has_bean_27 = has_opp_bean.to(dtype).unsqueeze(1).expand(-1, TILE_TYPE_COUNT)
    orig_sh_27 = orig_sh.expand(-1, TILE_TYPE_COUNT)

    eff_minus_orig = ((eff_copies - orig_eff) / 8.0).clamp(min=-2.0, max=2.0)
    lw_minus_orig = ((live_wait - orig_lw) / 4.0).clamp(min=-2.0, max=2.0)
    lw_no_loss = ((orig_sh_27 < 0.5) & (live_wait >= orig_lw - 0.5)).to(dtype)
    wait_hu_diff = ((max_wait_hu - orig_wait_hu) / 15.0).clamp(min=-2.0, max=2.0)
    big_route_diff = (big_routes - orig_big).clamp(min=-1.0, max=1.0)
    concealed_ge2 = (concealed >= 1.5).to(dtype)
    cur_logit_minus_best = torch.where(
        active & torch.isfinite(disc_logits),
        ((disc_logits - best_logit.unsqueeze(1)) / 4.0).clamp(min=-3.0, max=0.0),
        torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=dtype),
    )

    feats = torch.stack(
        (
            table_vis / 3.0,
            is_live0.to(dtype),
            is_vis1.to(dtype),
            is_vis2p.to(dtype),
            genb_all_threat.to(dtype),
            genb_any_threat.to(dtype),
            genb_all_ready.to(dtype),
            recent_pass_bool.to(dtype),
            suji_threat.to(dtype),
            kabe.to(dtype),
            is_middle.to(dtype),
            is_terminal.to(dtype),
            (danger / 5.0).clamp(min=-2.0, max=2.0),
            danger_minus_min,
            (orig_sh_27 < 0.5).to(dtype),
            ((orig_sh_27 >= 0.5) & (orig_sh_27 < 1.5)).to(dtype),
            (danger_drop / 5.0).clamp(min=0.0, max=3.0),
            eff_minus_orig,
            orig_is_live0,
            lw_minus_orig,
            lw_no_loss,
            wait_hu_diff,
            big_route_diff,
            orig_table_vis / 3.0,
            concealed_ge2,
            is_hot_27,
            has_ready_27,
            has_bean_27,
            max_opp_melds,
            wall_rem,
            cur_logit_minus_best,
        ),
        dim=-1,
    )
    feats = feats * active.unsqueeze(-1).to(dtype)
    return feats, active


class DefenseRelativeAdapter(nn.Module):
    """Zero-initialized unidirectional non-negative residual adapter for sh<=1 zero-cost safe tie-breaking."""

    def __init__(self, config: V4ActorConfig):
        super().__init__()
        hidden = int(config.defense_adapter_hidden_dim)
        if hidden < 4:
            raise ValueError("defense adapter hidden dimension must be at least 4")
        self.network = nn.Sequential(
            nn.Linear(DEFENSE_ADAPTER_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_from_features(self, explicit_features: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.network(explicit_features).squeeze(-1))

    def forward(
        self,
        batch: V4TensorBatch,
        cur_logits: torch.Tensor,
        base_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        explicit, active = compute_defense_relative_features(batch, cur_logits, base_valid)
        if not active.any():
            return torch.zeros(
                (cur_logits.shape[0], TILE_TYPE_COUNT),
                device=cur_logits.device,
                dtype=cur_logits.dtype,
            ), active
        return self.forward_from_features(explicit), active


def compute_early_discard_relative_features(
    batch: V4TensorBatch,
    cur_logits: torch.Tensor,
    base_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 22 explicit effective-draw, big-hand, and pair-protection features for shanten in {2, 3}.

    Strict guardrails:
      - Active ONLY when no Hu is legal and min_sh in {2, 3}
      - Skips the entire row if pre-adapter argmax is a fixed chicken (8p=16 or 1s=18) to preserve ChongfengAdapter
      - Excludes fixed chickens (8p=16, 1s=18) from active candidates
      - Only acts on min-shanten legal discards with at least 2 eligible candidates
    """
    device = cur_logits.device
    dtype = cur_logits.dtype
    batch_size = cur_logits.shape[0]

    legal_hu = batch.action_legal & (
        (batch.action_type == V4_TSUMO_TYPE)
        | (batch.action_type == V4_RON_TYPE)
    )
    has_hu = legal_hu.any(dim=1)  # (B,)

    legal_d = (
        base_valid[:, :TILE_TYPE_COUNT]
        & (batch.action_type[:, :TILE_TYPE_COUNT] == V4_DISCARD_TYPE)
    )  # (B, 27)

    summary = batch.discard_post_hand_summary.to(dtype=dtype)  # (B, 27, 33)
    tiles = batch.discard_post_hand_tiles.to(dtype=dtype)      # (B, 27, 27, 21)

    route_prog = summary[:, :, 1:4]
    best_prog = route_prog.amax(dim=-1)  # (B, 27)
    shanten = torch.round(8.0 - 9.0 * best_prog)  # (B, 27)
    min_sh = shanten.masked_fill(~legal_d, 99.0).amin(dim=1, keepdim=True)  # (B, 1)

    in_sh23 = ((min_sh == 2.0) | (min_sh == 3.0)).squeeze(1)  # (B,)

    disc_logits = cur_logits[:, :TILE_TYPE_COUNT].detach()
    safe_disc_logits = torch.where(
        legal_d & torch.isfinite(disc_logits),
        disc_logits,
        torch.full((batch_size, TILE_TYPE_COUNT), -1.0e9, device=device, dtype=dtype),
    )
    orig_idx = safe_disc_logits.argmax(dim=1)  # (B,)
    row_arange = torch.arange(batch_size, device=device)
    orig_sh = shanten[row_arange, orig_idx]  # (B,)

    orig_is_chicken = (orig_idx == 16) | (orig_idx == 18)  # (B,)
    orig_is_min_sh = orig_sh <= (min_sh.squeeze(1) + 0.1)

    is_fixed_chicken = torch.zeros((1, TILE_TYPE_COUNT), device=device, dtype=torch.bool)
    is_fixed_chicken[:, 16] = True
    is_fixed_chicken[:, 18] = True

    big_routes = torch.stack(
        (
            summary[:, :, 2],
            summary[:, :, 3],
            summary[:, :, 10],
            summary[:, :, 16],
            summary[:, :, 22],
        ),
        dim=-1,
    ).amax(dim=-1)  # (B, 27)
    orig_big = big_routes[row_arange, orig_idx].unsqueeze(1)  # (B, 1)

    concealed = torch.round(batch.hand_tiles[:, :, 0].to(dtype=dtype) * 4.0)
    orig_concealed = concealed[row_arange, orig_idx].unsqueeze(1)  # (B, 1)

    # Guardrails backed by 256k-game replay:
    # 1) Never touch fixed chickens (1s/8p)
    # 2) Never worsen big-hand route progress (-1.24, -5.8 sigma)
    # 3) Never break a pair when orig discarded a singleton (-0.71)
    big_ok = big_routes >= (orig_big - 0.05)
    pair_ok = (concealed < 1.5) | (orig_concealed >= 1.5)

    row_ok = in_sh23 & (~has_hu) & (~orig_is_chicken) & orig_is_min_sh
    eligible_base = (
        row_ok.unsqueeze(1)
        & legal_d
        & (shanten <= min_sh + 0.1)
        & (~is_fixed_chicken)
        & big_ok
        & pair_ok
    )
    if not eligible_base.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, EARLY_DISCARD_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool),
        )

    route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)
    eff_copies = (
        (tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).to(dtype))
        .amax(dim=-1)
        .sum(dim=-1)
        * 4.0
    ).clamp_min(0.0)  # (B, 27)
    orig_eff = eff_copies[row_arange, orig_idx].unsqueeze(1)  # (B, 1)

    # Strict efficiency-gap guardrail backed by 256k-game replay:
    # sh=2 requires gap >= 3 (gap 1-2 is -0.454); sh=3 requires gap >= 2 (+0.65 ~ +1.08)
    # Only apply non-negative boost strictly to better_alt so orig NEVER drops below
    # excluded tiles (1s/8p fixed chickens, pair-breaks, or big-hand-breaking discards).
    gap_thresh = torch.where(min_sh == 2.0, torch.full_like(min_sh, 2.5), torch.full_like(min_sh, 1.5))
    better_alt = eligible_base & (eff_copies >= (orig_eff + gap_thresh))
    active = better_alt  # (B, 27)
    if not active.any():
        return (
            torch.zeros((batch_size, TILE_TYPE_COUNT, EARLY_DISCARD_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            active,
        )

    has_active = active.any(dim=1, keepdim=True)
    is_orig_mask = torch.arange(TILE_TYPE_COUNT, device=device).unsqueeze(0) == orig_idx.unsqueeze(1)
    active_with_orig = active | (has_active & is_orig_mask)

    def _active_max(vals: torch.Tensor) -> torch.Tensor:
        m = vals.masked_fill(~active_with_orig, -1.0e9).amax(dim=1, keepdim=True)
        return torch.where(has_active, m, torch.zeros_like(m))

    max_eff = _active_max(eff_copies).clamp_min(0.0)
    max_big = _active_max(big_routes)

    visible_ratio = batch.hand_tiles[:, :, 1].to(dtype=dtype)
    ranks = (torch.arange(TILE_TYPE_COUNT, device=device) % 9).view(1, TILE_TYPE_COUNT)
    is_terminal = ((ranks == 0) | (ranks == 8)).to(dtype).expand(batch_size, -1)
    is_middle = ((ranks >= 2) & (ranks <= 6)).to(dtype).expand(batch_size, -1)

    wall_rem = batch.context[:, 0:1].to(dtype=dtype).expand(-1, TILE_TYPE_COUNT)
    self_melds = batch.player_summary[:, 0, 8:9].to(dtype=dtype).expand(-1, TILE_TYPE_COUNT)
    is_sh2 = (min_sh == 2.0).to(dtype).expand(-1, TILE_TYPE_COUNT)
    is_sh3 = (min_sh == 3.0).to(dtype).expand(-1, TILE_TYPE_COUNT)

    safe_base = torch.where(
        active_with_orig & torch.isfinite(disc_logits),
        disc_logits,
        torch.full((batch_size, TILE_TYPE_COUNT), -1.0e9, device=device, dtype=dtype),
    )
    max_base = _active_max(safe_base)
    base_logit_gap = torch.where(
        active_with_orig,
        ((safe_base - max_base) / 4.0).clamp(min=-3.0, max=0.0),
        torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=dtype),
    )
    base_prob = torch.where(
        has_active,
        torch.softmax(safe_base, dim=-1),
        torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=dtype),
    )

    log_eff = torch.log1p(eff_copies) / torch.log1p(torch.tensor(36.0, device=device, dtype=dtype))
    eff_scaled = (eff_copies / 24.0).clamp(max=2.0)
    eff_gap = ((eff_copies - max_eff) / 12.0).clamp(min=-2.0, max=0.0)
    eff_ratio = eff_copies / max_eff.clamp_min(1.0)
    is_max_eff = (eff_copies >= max_eff - 0.5).to(dtype)
    eff_vs_orig = ((eff_copies - orig_eff) / 12.0).clamp(min=-2.0, max=2.0)
    eff_gain_ge3 = (eff_copies >= orig_eff + 2.5).to(dtype)
    eff_gain_ge5 = (eff_copies >= orig_eff + 4.5).to(dtype)
    big_gap = (big_routes - max_big).clamp(min=-1.0, max=0.0)
    lose_big_vs_orig = (big_routes < orig_big - 0.05).to(dtype)
    concealed_eq1 = (concealed < 1.5).to(dtype)
    concealed_ge2 = (concealed >= 1.5).to(dtype)

    feats = torch.stack(
        (
            is_sh2,
            is_sh3,
            log_eff,
            eff_scaled,
            eff_gap,
            eff_ratio,
            is_max_eff,
            eff_vs_orig,
            eff_gain_ge3,
            eff_gain_ge5,
            big_routes,
            big_gap,
            lose_big_vs_orig,
            concealed_eq1,
            concealed_ge2,
            is_terminal,
            is_middle,
            visible_ratio,
            wall_rem,
            self_melds,
            base_logit_gap,
            base_prob,
        ),
        dim=-1,
    )
    feats = feats * active.unsqueeze(-1).to(dtype)
    return feats, active


class EarlyDiscardRelativeAdapter(nn.Module):
    """Zero-initialized residual adapter for shanten in {2, 3} discard efficiency."""

    def __init__(self, config: V4ActorConfig):
        super().__init__()
        hidden = int(config.early_discard_adapter_hidden_dim)
        if hidden < 4:
            raise ValueError("early discard adapter hidden dimension must be at least 4")
        self.network = nn.Sequential(
            nn.Linear(EARLY_DISCARD_ADAPTER_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_from_features(self, explicit_features: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.network(explicit_features).squeeze(-1))

    def forward(
        self,
        batch: V4TensorBatch,
        cur_logits: torch.Tensor,
        base_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        explicit, active = compute_early_discard_relative_features(batch, cur_logits, base_valid)
        if not active.any():
            return torch.zeros(
                (cur_logits.shape[0], TILE_TYPE_COUNT),
                device=cur_logits.device,
                dtype=cur_logits.dtype,
            ), active
        return self.forward_from_features(explicit), active


def compute_pon_relative_features(
    batch: V4TensorBatch,
    cur_logits: torch.Tensor,
    base_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 24 explicit Pon-vs-Pass features and signed unidirectional regime masks.

    Strictly active ONLY when:
      - PON (81) and PASS (85) are legal, no Hu (TSUMO/RON) is legal, DAIMINKAN (82) is NOT legal
      - pon_follow_up_mask has at least one legal post-pon discard
      - Decision falls into one of two disjoint, empirically verified (+3.0 to +15.9 sigma) regimes:
        1) Boost-PON (sign = +1.0, delta >= 0.0):
           - sh_delta < 0 (shanten-improving Pon: +5.93, +15.9 sigma)
           - OR fixed chicken (8p/1s) at sh_delta == 0 with (pre_sh >= 1 or post_lw >= 1)
             and (pre_sh <= 1 or post_eff >= pre_eff) (+5.01, +7.9 sigma)
        2) Suppress-PON (sign = -1.0, delta <= 0.0):
           - non-chicken at sh_delta == 0 & pre_sh == 0 with post_lw <= pre_lw and post_max_hu <= pre_max_hu
             (+1.44, +3.8 sigma)
           - OR non-chicken at sh_delta == 0 & pre_sh == 1 with post_eff <= pre_eff - 4
             (+2.13, +3.0 sigma)

    Returns:
        features: (B, 24) float32 tensor
        active:   (B,) bool tensor
        sign:     (B,) float32 tensor in {-1.0, 0.0, +1.0}
    """
    device = cur_logits.device
    dtype = cur_logits.dtype
    batch_size = cur_logits.shape[0]

    legal_hu = batch.action_legal & (
        (batch.action_type == V4_TSUMO_TYPE)
        | (batch.action_type == V4_RON_TYPE)
    )
    has_hu = legal_hu.any(dim=1)  # (B,)

    legal_pon = base_valid[:, V4_PON_ACTION_ID] & (batch.action_type[:, V4_PON_ACTION_ID] == V4_PON_TYPE)
    legal_pass = base_valid[:, V4_PASS_ACTION_ID]
    legal_daiminkan = batch.action_legal[:, V4_DAIMINKAN_ACTION_ID] & (
        batch.action_type[:, V4_DAIMINKAN_ACTION_ID] == V4_DAIMINKAN_TYPE
    )
    pon_mask = batch.pon_follow_up_mask  # (B, 27) bool
    has_follow = pon_mask.any(dim=1)     # (B,)

    row_ok = legal_pon & legal_pass & (~has_hu) & (~legal_daiminkan) & has_follow
    if not row_ok.any():
        return (
            torch.zeros((batch_size, PON_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            torch.zeros((batch_size,), device=device, dtype=torch.bool),
            torch.zeros((batch_size,), device=device, dtype=dtype),
        )

    # Pre-pon hand metrics
    pre_sum = batch.hand_summary.to(dtype=dtype)    # (B, 33)
    pre_tiles = batch.hand_tiles.to(dtype=dtype)    # (B, 27, 21)
    pre_route_prog = pre_sum[:, 1:4]                # (B, 3)
    pre_best_prog = pre_route_prog.amax(dim=-1)     # (B,)
    pre_sh = torch.round(8.0 - 9.0 * pre_best_prog) # (B,)
    pre_route_is_best = pre_route_prog >= (pre_best_prog.unsqueeze(-1) - 1e-4)  # (B, 3)
    pre_eff = (
        (pre_tiles[:, :, 3:6] * pre_route_is_best.unsqueeze(1).to(dtype))
        .amax(dim=-1)
        .sum(dim=-1)
        * 4.0
    ).clamp_min(0.0)  # (B,)
    pre_lw = (pre_sum[:, 32] * 108.0).clamp_min(0.0)  # (B,)
    pre_max_hu = (
        (pre_tiles[:, :, 19] * (pre_tiles[:, :, 10] > 0.5).to(dtype))
        .amax(dim=-1)
        * 45.0
    )  # (B,)
    pre_big_prog = torch.stack(
        (pre_sum[:, 2], pre_sum[:, 3], pre_sum[:, 10], pre_sum[:, 16], pre_sum[:, 22]),
        dim=-1,
    ).amax(dim=-1)  # (B,)

    # Post-pon follow-up metrics over legal post-pon discards
    post_sum = batch.pon_follow_up_summary.to(dtype=dtype)  # (B, 27, 33)
    post_tiles = batch.pon_follow_up_tiles.to(dtype=dtype)  # (B, 27, 27, 21)
    post_route_prog = post_sum[:, :, 1:4]                   # (B, 27, 3)
    post_best_prog = post_route_prog.amax(dim=-1)           # (B, 27)
    post_sh_27 = torch.round(8.0 - 9.0 * post_best_prog)    # (B, 27)
    post_min_sh = post_sh_27.masked_fill(~pon_mask, 99.0).amin(dim=1)  # (B,)
    at_min = pon_mask & (post_sh_27 <= (post_min_sh.unsqueeze(1) + 0.1))  # (B, 27)

    post_route_is_best = post_route_prog >= (post_best_prog.unsqueeze(-1) - 1e-4)  # (B, 27, 3)
    post_eff_27 = (
        (post_tiles[:, :, :, 3:6] * post_route_is_best.unsqueeze(2).to(dtype))
        .amax(dim=-1)
        .sum(dim=-1)
        * 4.0
    ).clamp_min(0.0)  # (B, 27)
    post_lw_27 = (post_sum[:, :, 32] * 108.0).clamp_min(0.0)  # (B, 27)
    post_hu_27 = (
        (post_tiles[:, :, :, 19] * (post_tiles[:, :, :, 10] > 0.5).to(dtype))
        .amax(dim=-1)
        * 45.0
    )  # (B, 27)
    post_big_27 = torch.stack(
        (
            post_sum[:, :, 2],
            post_sum[:, :, 3],
            post_sum[:, :, 10],
            post_sum[:, :, 16],
            post_sum[:, :, 22],
        ),
        dim=-1,
    ).amax(dim=-1)  # (B, 27)

    post_eff = post_eff_27.masked_fill(~at_min, -1.0).amax(dim=1).clamp_min(0.0)
    post_lw = post_lw_27.masked_fill(~at_min, -1.0).amax(dim=1).clamp_min(0.0)
    post_max_hu = post_hu_27.masked_fill(~at_min, -1.0).amax(dim=1).clamp_min(0.0)
    post_big_prog = post_big_27.masked_fill(~pon_mask, -1.0).amax(dim=1).clamp_min(0.0)

    # Pon tile identity & responsibility-chicken flag
    pon_tile = batch.action_tile[:, V4_PON_ACTION_ID].clamp(min=0, max=TILE_TYPE_COUNT - 1)  # (B,)
    is_fixed_chicken = (pon_tile == 16) | (pon_tile == 18)  # (B,)
    pt = batch.player_tiles.to(dtype=dtype)  # (B, 4, 27, 4)
    row_arange = torch.arange(batch_size, device=device)
    ever_disc_all = torch.round((pt[:, :, :, 0] + pt[:, :, :, 1]).sum(dim=1) * 4.0)  # (B, 27)
    ever_meld_all = torch.round(pt[:, :, :, 2].sum(dim=1) * 4.0)                     # (B, 27)
    ever_disc_pon = ever_disc_all[row_arange, pon_tile]  # (B,)
    ever_meld_pon = ever_meld_all[row_arange, pon_tile]  # (B,)
    is_resp_chicken_pon = is_fixed_chicken & (ever_disc_pon <= 1.5) & (ever_meld_pon < 0.5)

    sh_improve = post_min_sh < (pre_sh - 0.5)
    sh_same = (post_min_sh >= (pre_sh - 0.5)) & (post_min_sh <= (pre_sh + 0.5))

    # Signed unidirectional regimes backed by 252k-game counterfactual replay
    boost_chicken = (
        is_fixed_chicken
        & sh_same
        & ((pre_sh >= 0.5) | (post_lw >= 0.5))
        & ((pre_sh <= 1.5) | (post_eff >= pre_eff - 0.5))
    )
    boost_mask = row_ok & (sh_improve | boost_chicken)

    suppress_sh0 = (
        (~is_fixed_chicken)
        & sh_same
        & (pre_sh < 0.5)
        & (post_lw <= pre_lw + 0.5)
        & (post_max_hu <= pre_max_hu + 0.5)
    )
    suppress_sh1 = (
        (~is_fixed_chicken)
        & sh_same
        & (pre_sh >= 0.5)
        & (pre_sh < 1.5)
        & (post_eff <= pre_eff - 3.5)
    )
    suppress_mask = row_ok & (~boost_mask) & (suppress_sh0 | suppress_sh1)

    active = boost_mask | suppress_mask
    sign = boost_mask.to(dtype) - suppress_mask.to(dtype)
    if not active.any():
        return (
            torch.zeros((batch_size, PON_ADAPTER_FEATURE_DIM), device=device, dtype=dtype),
            active,
            sign,
        )

    self_melds = torch.round(batch.player_summary[:, 0, 8].to(dtype=dtype) * 4.0)
    wall_rem = batch.context[:, 0].to(dtype=dtype)
    any_opp_ready = (
        (batch.ready_kinds[:, 1:4] != 0) | (batch.player_summary[:, 1:4, 10] > 0.5)
    ).any(dim=1).to(dtype)
    any_opp_bean = (batch.player_summary[:, 1:4, 4:7].sum(dim=-1) > 0.01).any(dim=1).to(dtype)

    pon_l = cur_logits[:, V4_PON_ACTION_ID].detach()
    pass_l = cur_logits[:, V4_PASS_ACTION_ID].detach()
    base_margin = torch.where(
        active & torch.isfinite(pon_l) & torch.isfinite(pass_l),
        ((pon_l - pass_l) / 4.0).clamp(min=-3.0, max=3.0),
        torch.zeros((batch_size,), device=device, dtype=dtype),
    )

    feats = torch.stack(
        (
            boost_mask.to(dtype),
            suppress_mask.to(dtype),
            sh_improve.to(dtype),
            is_fixed_chicken.to(dtype),
            is_resp_chicken_pon.to(dtype),
            (pre_sh < 0.5).to(dtype),
            ((pre_sh >= 0.5) & (pre_sh < 1.5)).to(dtype),
            ((pre_sh >= 1.5) & (pre_sh < 2.5)).to(dtype),
            (pre_sh >= 2.5).to(dtype),
            (pre_eff / 24.0).clamp(max=2.0),
            (post_eff / 24.0).clamp(max=2.0),
            ((post_eff - pre_eff) / 12.0).clamp(min=-2.0, max=2.0),
            (pre_lw / 8.0).clamp(max=2.0),
            ((post_lw - pre_lw) / 8.0).clamp(min=-2.0, max=2.0),
            ((post_max_hu - pre_max_hu) / 15.0).clamp(min=-2.0, max=2.0),
            (post_big_prog - pre_big_prog).clamp(min=-1.0, max=1.0),
            pre_big_prog,
            post_big_prog,
            (self_melds < 0.5).to(dtype),
            (self_melds / 4.0).clamp(max=1.0),
            wall_rem,
            any_opp_ready,
            any_opp_bean,
            base_margin,
        ),
        dim=-1,
    )
    feats = feats * active.unsqueeze(-1).to(dtype)
    return feats, active, sign


class PonRelativeAdapter(nn.Module):
    """Zero-initialized signed unidirectional residual adapter on PON (81) vs PASS (85)."""

    def __init__(self, config: V4ActorConfig):
        super().__init__()
        hidden = int(config.pon_adapter_hidden_dim)
        if hidden < 4:
            raise ValueError("pon adapter hidden dimension must be at least 4")
        self.network = nn.Sequential(
            nn.Linear(PON_ADAPTER_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward_from_features(
        self,
        explicit_features: torch.Tensor,
        sign: torch.Tensor,
    ) -> torch.Tensor:
        return sign * torch.relu(self.network(explicit_features).squeeze(-1))

    def forward(
        self,
        batch: V4TensorBatch,
        cur_logits: torch.Tensor,
        base_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        explicit, active, sign = compute_pon_relative_features(batch, cur_logits, base_valid)
        if not active.any():
            return torch.zeros(
                (cur_logits.shape[0],),
                device=cur_logits.device,
                dtype=cur_logits.dtype,
            ), active
        return self.forward_from_features(explicit, sign), active


class OpponentWaitPredictor(nn.Module):
    """Lightweight weight-shared per-opponent legal-Ron wait predictor (Suit-Conv1D + River GRU)."""

    def __init__(
        self,
        tile_dim: int = WAIT_DEFENSE_TILE_DIM,
        ctx_dim: int = WAIT_DEFENSE_CTX_DIM,
        hidden: int = 64,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.tile_emb = nn.Embedding(TILE_TYPE_COUNT + 1, 16, padding_idx=TILE_TYPE_COUNT)
        self.seq_gru = nn.GRU(input_size=16 + 3, hidden_size=self.hidden, num_layers=1, batch_first=True)
        self.conv_in = nn.Conv1d(tile_dim, self.hidden, kernel_size=3, padding=1)
        self.conv_b1 = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
        )
        self.conv_b2 = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=3, padding=1),
        )
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_dim, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
        )
        self.opp_fuse = nn.Sequential(
            nn.Linear(self.hidden * 3, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.GELU(),
        )
        self.head_has_ron = nn.Linear(self.hidden, 1)
        self.head_has_tenpai = nn.Linear(self.hidden, 1)
        self.tile_head = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 2),
        )

    def forward(self, tile_feats, seq_tiles, seq_turn, seq_called, seq_valid, ctx_feats):
        n = tile_feats.shape[0]
        emb = self.tile_emb(seq_tiles)
        seq_in = torch.cat(
            (emb, seq_turn.unsqueeze(-1), seq_called.unsqueeze(-1), seq_valid.unsqueeze(-1)),
            dim=-1,
        )
        _, h_seq = self.seq_gru(seq_in)
        h_seq = h_seq.squeeze(0)

        x = tile_feats.view(n * 3, 9, -1).transpose(1, 2)
        h = self.conv_in(x)
        h = h + self.conv_b1(h)
        h = h + self.conv_b2(h)
        h_tiles = F.gelu(h).transpose(1, 2).reshape(n, TILE_TYPE_COUNT, self.hidden)
        h_pool = h_tiles.mean(dim=1)

        h_ctx = self.ctx_mlp(ctx_feats)
        h_opp = self.opp_fuse(torch.cat((h_seq, h_pool, h_ctx), dim=-1))

        logit_has_ron = self.head_has_ron(h_opp).squeeze(-1)
        logit_has_tenpai = self.head_has_tenpai(h_opp).squeeze(-1)
        tile_cat = torch.cat((h_tiles, h_opp.unsqueeze(1).expand(-1, TILE_TYPE_COUNT, -1)), dim=-1)
        t_out = self.tile_head(tile_cat)
        return logit_has_ron, logit_has_tenpai, t_out[:, :, 0], t_out[:, :, 1]


def _extract_opp_wait_inputs_from_v4_batch(
    batch: V4TensorBatch,
    sub_idx: torch.Tensor,
    device: torch.device,
):
    """Exact 1:1 mapping from V4TensorBatch[sub_idx] to OpponentWaitPredictor inputs."""
    bsz = int(sub_idx.shape[0])
    wall_rem = batch.context[sub_idx, 0].to(dtype=torch.float32)
    is_hot = (batch.hot_discard_player[sub_idx] == 0).to(dtype=torch.float32)
    self_hand = torch.round(batch.hand_tiles[sub_idx, :, 0].to(dtype=torch.float32) * 4.0)
    all_vis = torch.round(batch.hand_tiles[sub_idx, :, 1].to(dtype=torch.float32) * 4.0)
    dtiles = batch.discard_tiles[sub_idx].to(dtype=torch.long)
    dplayers = batch.discard_players[sub_idx].to(dtype=torch.long)
    dcalled = batch.discard_called[sub_idx].to(dtype=torch.float32)
    dlen = batch.discard_valid[sub_idx].sum(dim=1).to(dtype=torch.long)
    opp_river = torch.round(batch.player_tiles[sub_idx, 1:4, :, 0].to(dtype=torch.float32) * 4.0)
    opp_called = torch.round(batch.player_tiles[sub_idx, 1:4, :, 1].to(dtype=torch.float32) * 4.0)
    opp_meld = torch.round(batch.player_tiles[sub_idx, 1:4, :, 2].to(dtype=torch.float32) * 4.0)
    opp_sum = batch.player_summary[sub_idx, 1:4, :].to(dtype=torch.float32)
    opp_ready = batch.ready_kinds[sub_idx, 1:4].to(dtype=torch.long)

    pos72 = torch.arange(MAX_DISCARD_EVENTS, device=device).unsqueeze(0)
    valid72 = pos72 < dlen.unsqueeze(1)
    rec4_m = valid72 & (pos72 >= (dlen.unsqueeze(1) - 4))
    rec4_cnt = torch.zeros((bsz, TILE_TYPE_COUNT + 1), device=device, dtype=torch.float32)
    rec4_cnt.scatter_add_(1, dtiles.clamp(max=TILE_TYPE_COUNT), rec4_m.float())
    global_rec4 = (rec4_cnt[:, :TILE_TYPE_COUNT] > 0.5).float()

    turn_frac = (pos72.float() + 1.0) / float(MAX_DISCARD_EVENTS)
    seq_tiles = torch.full((bsz, 3, WAIT_DEFENSE_MAX_OPP_SEQ), TILE_TYPE_COUNT, device=device, dtype=torch.long)
    seq_turn = torch.zeros((bsz, 3, WAIT_DEFENSE_MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_called = torch.zeros((bsz, 3, WAIT_DEFENSE_MAX_OPP_SEQ), device=device, dtype=torch.float32)
    seq_valid = torch.zeros((bsz, 3, WAIT_DEFENSE_MAX_OPP_SEQ), device=device, dtype=torch.float32)
    opp_last_turn = torch.zeros((bsz, 3, TILE_TYPE_COUNT), device=device, dtype=torch.float32)
    opp_first_turn = torch.ones((bsz, 3, TILE_TYPE_COUNT), device=device, dtype=torch.float32)

    for r in range(3):
        rel_id = r + 1
        m_r = valid72 & (dplayers == rel_id)
        key = torch.where(m_r, pos72 + 100, pos72)
        order = torch.argsort(key, dim=1)
        tail_idx = order[:, -WAIT_DEFENSE_MAX_OPP_SEQ:]
        tail_m = torch.gather(m_r, 1, tail_idx)
        tail_t = torch.gather(dtiles, 1, tail_idx)
        tail_c = torch.gather(dcalled, 1, tail_idx)
        tail_tf = torch.gather(turn_frac.expand(bsz, -1), 1, tail_idx)

        seq_tiles[:, r] = torch.where(tail_m, tail_t, torch.full_like(tail_t, TILE_TYPE_COUNT))
        seq_turn[:, r] = torch.where(tail_m, tail_tf, torch.zeros_like(tail_tf))
        seq_called[:, r] = torch.where(tail_m, tail_c, torch.zeros_like(tail_c))
        seq_valid[:, r] = tail_m.float()

        t_clamped = dtiles.clamp(max=TILE_TYPE_COUNT)
        lt = torch.zeros((bsz, TILE_TYPE_COUNT + 1), device=device, dtype=torch.float32)
        lt.scatter_reduce_(
            1,
            t_clamped,
            torch.where(m_r, turn_frac.expand(bsz, -1), torch.zeros((bsz, MAX_DISCARD_EVENTS), device=device)),
            reduce="amax",
            include_self=True,
        )
        opp_last_turn[:, r] = lt[:, :TILE_TYPE_COUNT]

        ft = torch.ones((bsz, TILE_TYPE_COUNT + 1), device=device, dtype=torch.float32)
        ft.scatter_reduce_(
            1,
            t_clamped,
            torch.where(m_r, turn_frac.expand(bsz, -1), torch.ones((bsz, MAX_DISCARD_EVENTS), device=device)),
            reduce="amin",
            include_self=True,
        )
        opp_first_turn[:, r] = torch.where(
            opp_river[:, r] > 0.5,
            ft[:, :TILE_TYPE_COUNT],
            torch.zeros((bsz, TILE_TYPE_COUNT), device=device),
        )

    all_vis_3 = all_vis.unsqueeze(1).expand(-1, 3, -1)
    self_hand_3 = self_hand.unsqueeze(1).expand(-1, 3, -1)
    table_vis_3 = (all_vis_3 - self_hand_3).clamp(min=0.0, max=4.0)
    grec4_3 = global_rec4.unsqueeze(1).expand(-1, 3, -1)

    meld_suit = opp_meld.view(bsz, 3, 3, 9).sum(dim=-1)
    meld_suit_ratio = (meld_suit / meld_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)).repeat_interleave(9, dim=-1)
    river_suit = opp_river.view(bsz, 3, 3, 9).sum(dim=-1)
    river_suit_ratio = (river_suit / river_suit.sum(dim=-1, keepdim=True).clamp_min(1.0)).repeat_interleave(9, dim=-1)

    or_39 = (opp_river > 0.5).view(bsz, 3, 3, 9)
    suji_39 = torch.zeros_like(or_39)
    suji_39[:, :, :, 3:] |= or_39[:, :, :, :-3]
    suji_39[:, :, :, :-3] |= or_39[:, :, :, 3:]
    opp_suji = suji_39.view(bsz, 3, TILE_TYPE_COUNT).float()

    vis_39 = (all_vis_3 >= 2.5).view(bsz, 3, 3, 9)
    kabe_39 = torch.zeros_like(vis_39)
    kabe_39[:, :, :, 1:] |= vis_39[:, :, :, :-1]
    kabe_39[:, :, :, :-1] |= vis_39[:, :, :, 1:]
    kabe = kabe_39.view(bsz, 3, TILE_TYPE_COUNT).float()

    ranks = (torch.arange(TILE_TYPE_COUNT, device=device) % 9).view(1, 1, TILE_TYPE_COUNT).expand(bsz, 3, -1)
    is_term = ((ranks == 0) | (ranks == 8)).float()
    is_28 = ((ranks == 1) | (ranks == 7)).float()
    is_cf = torch.zeros((1, 1, TILE_TYPE_COUNT), device=device, dtype=torch.float32)
    is_cf[:, :, 16] = 1.0
    is_cf[:, :, 18] = 1.0
    is_cf = is_cf.expand(bsz, 3, -1)

    tile_feats = torch.stack(
        (
            opp_river / 4.0,
            (opp_river > 0.5).float(),
            opp_called / 4.0,
            opp_meld / 4.0,
            (opp_meld > 0.5).float(),
            meld_suit_ratio,
            river_suit_ratio,
            all_vis_3 / 4.0,
            (all_vis_3 >= 3.5).float(),
            table_vis_3 / 4.0,
            (table_vis_3 < 0.5).float(),
            self_hand_3 / 4.0,
            grec4_3,
            opp_last_turn,
            opp_first_turn,
            opp_suji,
            kabe,
            is_term,
            is_28,
            is_cf,
        ),
        dim=-1,
    )

    ready_oh = F.one_hot(opp_ready.clamp(min=0, max=2), num_classes=3).float()
    has_bean = (opp_sum[:, :, 4:7].sum(dim=-1, keepdim=True) > 0.01).float()
    has_ready = ((opp_ready != 0) | (opp_sum[:, :, 10] > 0.5)).unsqueeze(-1).float()
    is_hot_3 = is_hot.view(bsz, 1, 1).expand(-1, 3, 1)
    has_passport = ((has_bean > 0.5) | (has_ready > 0.5) | (is_hot_3 > 0.5)).float()
    wall_3 = wall_rem.view(bsz, 1, 1).expand(-1, 3, 1)
    ctx_feats = torch.cat((opp_sum, ready_oh, wall_3, is_hot_3, has_passport), dim=-1)

    return (
        tile_feats.reshape(bsz * 3, TILE_TYPE_COUNT, WAIT_DEFENSE_TILE_DIM),
        seq_tiles.reshape(bsz * 3, WAIT_DEFENSE_MAX_OPP_SEQ),
        seq_turn.reshape(bsz * 3, WAIT_DEFENSE_MAX_OPP_SEQ),
        seq_called.reshape(bsz * 3, WAIT_DEFENSE_MAX_OPP_SEQ),
        seq_valid.reshape(bsz * 3, WAIT_DEFENSE_MAX_OPP_SEQ),
        ctx_feats.reshape(bsz * 3, WAIT_DEFENSE_CTX_DIM),
    )


class OpponentWaitDefenseAdapter(nn.Module):
    """Unidirectional non-negative zero-efficiency-loss safe discard tie-breaker powered by OpponentWaitPredictor."""

    def __init__(self, config: V4ActorConfig):
        super().__init__()
        self.p_min = float(config.wait_defense_p_min)
        self.lam_ron = float(config.wait_defense_lam_ron)
        self.predictor = OpponentWaitPredictor(
            tile_dim=WAIT_DEFENSE_TILE_DIM,
            ctx_dim=WAIT_DEFENSE_CTX_DIM,
            hidden=int(config.wait_defense_hidden_dim),
        )

    def forward(
        self,
        batch: V4TensorBatch,
        cur_logits: torch.Tensor,
        base_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = cur_logits.device
        dtype = cur_logits.dtype
        batch_size = cur_logits.shape[0]
        zero_delta = torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=dtype)
        zero_active = torch.zeros((batch_size, TILE_TYPE_COUNT), device=device, dtype=torch.bool)

        legal_hu = batch.action_legal & (
            (batch.action_type == V4_TSUMO_TYPE)
            | (batch.action_type == V4_RON_TYPE)
        )
        has_hu = legal_hu.any(dim=1)
        legal_d = (
            base_valid[:, :TILE_TYPE_COUNT]
            & (batch.action_type[:, :TILE_TYPE_COUNT] == V4_DISCARD_TYPE)
        )
        orig_act = cur_logits.detach().argmax(dim=1)
        orig_is_cf = (orig_act == 16) | (orig_act == 18)
        row_cand = (orig_act < TILE_TYPE_COUNT) & (~has_hu) & (~orig_is_cf) & (legal_d.sum(dim=1) >= 2)
        if not row_cand.any():
            return zero_delta, zero_active

        sub_idx = torch.where(row_cand)[0]
        inputs = _extract_opp_wait_inputs_from_v4_batch(batch, sub_idx, device)
        _, _, logit_rt, _ = self.predictor(*inputs)
        p_opp = torch.sigmoid(logit_rt).view(-1, 3, TILE_TYPE_COUNT)
        p_ron = 1.0 - torch.prod(1.0 - p_opp, dim=1)  # (K, 27)

        k_len = int(sub_idx.shape[0])
        sub_orig = orig_act[sub_idx]
        row_k = torch.arange(k_len, device=device)
        p_orig = p_ron[row_k, sub_orig].unsqueeze(1)
        high_risk = p_orig.squeeze(1) >= self.p_min
        if not high_risk.any():
            return zero_delta, zero_active

        hr_local = torch.where(high_risk)[0]
        hr_global = sub_idx[hr_local]
        m_len = int(hr_global.shape[0])
        row_m = torch.arange(m_len, device=device)

        hr_orig = sub_orig[hr_local]
        hr_p_ron = p_ron[hr_local]
        hr_p_orig = p_orig[hr_local]
        hr_legal_d = legal_d[hr_global]

        summary = batch.discard_post_hand_summary[hr_global].to(dtype=torch.float32)
        tiles = batch.discard_post_hand_tiles[hr_global].to(dtype=torch.float32)
        route_prog = summary[:, :, 1:4]
        best_prog = route_prog.amax(dim=-1)
        shanten = torch.round(8.0 - 9.0 * best_prog)
        orig_sh = shanten[row_m, hr_orig].unsqueeze(1)

        route_is_best = route_prog >= (best_prog.unsqueeze(-1) - 1e-4)
        eff = (
            (tiles[:, :, :, 3:6] * route_is_best.unsqueeze(2).float())
            .amax(dim=-1)
            .sum(dim=-1)
            * 4.0
        ).clamp_min(0.0)
        lw = (summary[:, :, 32] * 108.0).clamp_min(0.0)
        big_r = torch.stack(
            (summary[:, :, 2], summary[:, :, 3], summary[:, :, 10], summary[:, :, 16], summary[:, :, 22]),
            dim=-1,
        ).amax(dim=-1)

        orig_eff = eff[row_m, hr_orig].unsqueeze(1)
        orig_big = big_r[row_m, hr_orig].unsqueeze(1)

        is_cf = torch.zeros((1, TILE_TYPE_COUNT), device=device, dtype=torch.bool)
        is_cf[:, 16] = True
        is_cf[:, 18] = True
        is_orig = torch.arange(TILE_TYPE_COUNT, device=device).unsqueeze(0) == hr_orig.unsqueeze(1)

        eff_loss = (orig_eff - eff).clamp_min(0.0)
        p_drop = (hr_p_orig - hr_p_ron).clamp_min(0.0)

        elig = (
            hr_legal_d
            & (~is_orig)
            & (~is_cf)
            & (shanten <= orig_sh + 0.1)
            & (big_r >= orig_big - 0.05)
            & (eff_loss <= 0.1)
            & ((orig_sh >= 0.5) | (lw >= 0.5))
            & (p_drop > 0.01)
        )
        if not elig.any():
            return zero_delta, zero_active

        hr_delta = torch.where(elig, torch.relu(self.lam_ron * p_drop), torch.zeros_like(p_drop)).to(dtype=dtype)
        out_delta = zero_delta.clone()
        out_active = zero_active.clone()
        out_delta[hr_global] = hr_delta
        out_active[hr_global] = elig
        return out_delta, out_active


def v4_actor_architecture_version(config: V4ActorConfig) -> int:
    if config.wait_defense_adapter_enabled:
        return V4_WAIT_DEFENSE_ADAPTER_ARCHITECTURE_VERSION
    if config.pon_adapter_enabled:
        return V4_PON_ADAPTER_ARCHITECTURE_VERSION
    if config.early_discard_adapter_enabled:
        return V4_EARLY_DISCARD_ADAPTER_ARCHITECTURE_VERSION
    if config.defense_adapter_enabled:
        return V4_DEFENSE_ADAPTER_ARCHITECTURE_VERSION
    if config.chongfeng_adapter_enabled:
        return V4_CHONGFENG_ADAPTER_ARCHITECTURE_VERSION
    if config.discard_adapter_enabled:
        return V4_DISCARD_ADAPTER_ARCHITECTURE_VERSION
    return (
        V4_KAN_ADAPTER_ARCHITECTURE_VERSION
        if config.kan_adapter_enabled
        else V4_BASE_ACTOR_ARCHITECTURE_VERSION
    )


class V4PublicStateEncoder(nn.Module):
    """Encode the public V4 state without scoring candidate actions."""

    def __init__(self, config: V4ActorConfig = V4ActorConfig()):
        super().__init__()
        self.config = config
        self.tile_embedding = nn.Embedding(
            V4_TILE_PAD + 1,
            config.tile_embedding_dim,
            padding_idx=V4_TILE_PAD,
        )
        self.player_embedding = nn.Embedding(
            V4_PLAYER_PAD + 1,
            config.player_embedding_dim,
            padding_idx=V4_PLAYER_PAD,
        )
        self.draw_kind_embedding = nn.Embedding(
            V4_DRAW_KIND_COUNT,
            config.draw_embedding_dim,
        )
        self.phase_embedding = nn.Embedding(
            V4_PHASE_COUNT,
            config.phase_embedding_dim,
        )
        self.ready_embedding = nn.Embedding(3, config.ready_embedding_dim)
        self.meld_type_embedding = nn.Embedding(
            V4_MELD_TYPE_COUNT,
            config.meld_type_embedding_dim,
        )

        self.hand_encoder = HandPatternEncoder(config)
        self.discard_history_encoder = DiscardHistoryEncoder(config)
        self.meld_history_encoder = MeldHistoryEncoder(config)
        self.player_encoder = PublicPlayerEncoder(config)
        progress_input = (
            V4_PROGRESS_DIM
            + V4_CONTEXT_DIM
            + config.draw_embedding_dim
            + config.phase_embedding_dim
            + config.tile_embedding_dim
            + 4 * config.player_embedding_dim
            + V4_PLAYER_COUNT * config.ready_embedding_dim
            + 2 * config.tile_embedding_dim
            + config.discard_hidden_dim
            + config.meld_event_hidden_dim
        )
        self.progress_encoder = _mlp(
            progress_input,
            config.progress_hidden_dim,
            config.progress_hidden_dim,
            config.dropout,
        )
        state_input = (
            config.hand_output_dim
            + V4_PLAYER_COUNT * config.player_output_dim
            + config.progress_hidden_dim
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_input, config.state_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.state_hidden_dim, config.state_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.state_hidden_dim),
        )

    def _tile_table(self) -> torch.Tensor:
        tile_ids = torch.arange(
            TILE_TYPE_COUNT,
            device=self.tile_embedding.weight.device,
        )
        return self.tile_embedding(tile_ids)

    def _player_table(self) -> torch.Tensor:
        player_ids = torch.arange(
            V4_PLAYER_COUNT,
            device=self.player_embedding.weight.device,
        )
        return self.player_embedding(player_ids)

    def encode_state(
        self,
        batch: V4TensorBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tile_table = self._tile_table()
        player_table = self._player_table()
        hand = self.hand_encoder(
            batch.hand_summary,
            batch.hand_tiles,
            tile_table,
        )
        global_discards, player_discards = self.discard_history_encoder(
            batch,
            self.tile_embedding,
            self.player_embedding,
        )
        global_melds, player_melds = self.meld_history_encoder(
            batch,
            self.tile_embedding,
            self.player_embedding,
            self.meld_type_embedding,
        )
        ready_embeddings = self.ready_embedding(batch.ready_kinds)
        players = self.player_encoder(
            batch.player_tiles,
            batch.player_summary,
            tile_table,
            player_table,
            player_discards,
            player_melds,
            ready_embeddings,
        )
        current_waits = self._tile_set_summary(
            batch.current_waits,
            tile_table,
        )
        locked_waits = self._tile_set_summary(
            batch.locked_ready_waits,
            tile_table,
        )
        progress = self.progress_encoder(torch.cat(
            (
                batch.progress,
                batch.context,
                self.draw_kind_embedding(batch.last_draw_kind),
                self.phase_embedding(batch.phase),
                self.player_embedding(batch.current_actor),
                self.tile_embedding(batch.current_discard),
                self.player_embedding(batch.current_discard_actor),
                self.player_embedding(batch.dealer),
                ready_embeddings.flatten(start_dim=1),
                current_waits,
                locked_waits,
                self.player_embedding(batch.hot_discard_player),
                global_discards,
                global_melds,
            ),
            dim=-1,
        ))
        state = self.state_encoder(torch.cat(
            (hand, players.flatten(start_dim=1), progress),
            dim=-1,
        ))
        return state, players

    @staticmethod
    def _tile_set_summary(
        membership: torch.Tensor,
        tile_table: torch.Tensor,
    ) -> torch.Tensor:
        counts = membership.sum(dim=-1, keepdim=True)
        weights = membership / counts.clamp_min(1.0)
        return torch.matmul(weights, tile_table)

    def forward(self, batch: V4TensorBatch) -> torch.Tensor:
        state, _ = self.encode_state(batch)
        return state


class V4Actor(V4PublicStateEncoder):
    """Shared semantic action scorer without a free 87-action embedding."""

    def __init__(self, config: V4ActorConfig = V4ActorConfig()):
        super().__init__(config)
        if config.family_hidden_dim < 2:
            raise ValueError("family hidden dimension must be at least two")
        self.action_type_embedding = nn.Embedding(
            V4_ACTION_TYPE_COUNT,
            config.action_type_embedding_dim,
            padding_idx=V4_ACTION_TYPE_COUNT - 1,
        )
        self.action_scalar_encoder = _mlp(
            V4_ACTION_SCALAR_DIM,
            config.action_scalar_hidden_dim,
            config.action_scalar_hidden_dim,
            config.dropout,
        )
        semantic_input = (
            config.action_type_embedding_dim
            + config.tile_embedding_dim
            + 2 * config.player_embedding_dim
            + 2 * config.player_output_dim
            + config.action_scalar_hidden_dim
            + config.tile_embedding_dim
            + 2 * config.hand_output_dim
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(semantic_input, config.action_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.action_hidden_dim, config.action_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.action_hidden_dim),
        )
        self.state_for_action = nn.Sequential(
            nn.Linear(config.state_hidden_dim, config.action_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.action_hidden_dim),
        )
        self.pon_follow_up_pool = MaskedAttentionPool(config.hand_output_dim)
        self.family_scorers = nn.ModuleList([
            ActionFamilyScorer(
                config.action_hidden_dim,
                config.family_hidden_dim,
                config.dropout,
            )
            for _ in range(V4_ACTION_FAMILY_COUNT - 1)
        ])
        self.kan_adapter = (
            KanRelativeAdapter(config.action_hidden_dim, config)
            if config.kan_adapter_enabled
            else None
        )
        self.discard_adapter = (
            DiscardRelativeAdapter(config.action_hidden_dim, config)
            if config.discard_adapter_enabled
            else None
        )
        self.chongfeng_adapter = (
            ChongfengRelativeAdapter(config)
            if config.chongfeng_adapter_enabled
            else None
        )
        self.defense_adapter = (
            DefenseRelativeAdapter(config)
            if config.defense_adapter_enabled
            else None
        )
        self.early_discard_adapter = (
            EarlyDiscardRelativeAdapter(config)
            if config.early_discard_adapter_enabled
            else None
        )
        self.pon_adapter = (
            PonRelativeAdapter(config)
            if config.pon_adapter_enabled
            else None
        )
        self.wait_defense_adapter = (
            OpponentWaitDefenseAdapter(config)
            if config.wait_defense_adapter_enabled
            else None
        )

    @staticmethod
    def _gather_player_tokens(
        players: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        padding = torch.zeros(
            players.shape[0],
            1,
            players.shape[-1],
            dtype=players.dtype,
            device=players.device,
        )
        padded = torch.cat((players, padding), dim=1)
        return torch.gather(
            padded,
            1,
            indices.unsqueeze(-1).expand(-1, -1, players.shape[-1]),
        )

    def encode_actions(
        self,
        batch: V4TensorBatch,
        players: torch.Tensor,
    ) -> torch.Tensor:
        tile_table = self._tile_table()
        discard_hands = self.hand_encoder(
            batch.discard_post_hand_summary,
            batch.discard_post_hand_tiles,
            tile_table,
        )
        safe_tiles = batch.action_tile.clamp(max=TILE_TYPE_COUNT - 1)
        gathered_discard_hands = torch.gather(
            discard_hands,
            1,
            safe_tiles.unsqueeze(-1).expand(
                -1,
                -1,
                discard_hands.shape[-1],
            ),
        )
        gathered_discard_hands = gathered_discard_hands * (
            batch.action_type == V4_DISCARD_TYPE
        ).unsqueeze(-1).to(gathered_discard_hands.dtype)

        pon_hands = self.hand_encoder(
            batch.pon_follow_up_summary,
            batch.pon_follow_up_tiles,
            tile_table,
        )
        pon_follow_up = self.pon_follow_up_pool(
            pon_hands,
            batch.pon_follow_up_mask,
        )
        pon_follow_up = pon_follow_up.unsqueeze(1) * (
            batch.action_type == V4_PON_TYPE
        ).unsqueeze(-1).to(pon_follow_up.dtype)

        wait_counts = batch.action_ready_waits.sum(dim=-1, keepdim=True)
        wait_weights = batch.action_ready_waits / wait_counts.clamp_min(1.0)
        ready_waits = torch.matmul(wait_weights, tile_table)

        source_tokens = self._gather_player_tokens(
            players,
            batch.action_source,
        )
        target_tokens = self._gather_player_tokens(
            players,
            batch.action_target,
        )
        semantic = torch.cat(
            (
                self.action_type_embedding(batch.action_type),
                self.tile_embedding(batch.action_tile),
                self.player_embedding(batch.action_source),
                self.player_embedding(batch.action_target),
                source_tokens,
                target_tokens,
                self.action_scalar_encoder(batch.action_scalar),
                ready_waits,
                gathered_discard_hands,
                pon_follow_up,
            ),
            dim=-1,
        )
        return self.action_encoder(semantic)

    def forward(self, batch: V4TensorBatch) -> torch.Tensor:
        state, players = self.encode_state(batch)
        actions = self.encode_actions(batch, players)
        action_state = self.state_for_action(state)
        family_scores = torch.stack(
            [scorer(action_state, actions) for scorer in self.family_scorers],
            dim=-1,
        )
        family_index = batch.action_family.clamp(
            min=0,
            max=len(self.family_scorers) - 1,
        )
        logits = torch.gather(
            family_scores,
            -1,
            family_index.unsqueeze(-1),
        ).squeeze(-1)
        base_valid = (
            batch.selectable_actions
            & (batch.action_family < len(self.family_scorers))
        )
        logits = logits.masked_fill(~base_valid, -torch.inf)
        if self.discard_adapter is not None:
            disc_delta, disc_active = self.discard_adapter(
                batch,
                logits,
                base_valid,
                action_state,
                actions,
            )
            if disc_active.any():
                padded_delta = torch.zeros_like(logits)
                padded_delta[:, :TILE_TYPE_COUNT] = torch.where(
                    disc_active,
                    disc_delta,
                    torch.zeros_like(disc_delta),
                )
                logits = logits + padded_delta
        if self.chongfeng_adapter is not None:
            cf_delta, cf_active = self.chongfeng_adapter(
                batch,
                logits,
                base_valid,
            )
            if cf_active.any():
                padded_cf = torch.zeros_like(logits)
                padded_cf[:, 16] = torch.where(
                    cf_active[:, 0],
                    cf_delta[:, 0],
                    torch.zeros_like(cf_delta[:, 0]),
                )
                padded_cf[:, 18] = torch.where(
                    cf_active[:, 1],
                    cf_delta[:, 1],
                    torch.zeros_like(cf_delta[:, 1]),
                )
                logits = logits + padded_cf
        if self.early_discard_adapter is not None:
            ed_delta, ed_active = self.early_discard_adapter(
                batch,
                logits,
                base_valid,
            )
            if ed_active.any():
                padded_ed = torch.zeros_like(logits)
                padded_ed[:, :TILE_TYPE_COUNT] = torch.where(
                    ed_active,
                    ed_delta,
                    torch.zeros_like(ed_delta),
                )
                logits = logits + padded_ed
        if self.defense_adapter is not None:
            def_delta, def_active = self.defense_adapter(
                batch,
                logits,
                base_valid,
            )
            if def_active.any():
                padded_def = torch.zeros_like(logits)
                padded_def[:, :TILE_TYPE_COUNT] = torch.where(
                    def_active,
                    def_delta,
                    torch.zeros_like(def_delta),
                )
                logits = logits + padded_def
        if self.pon_adapter is not None:
            pon_delta, pon_active = self.pon_adapter(
                batch,
                logits,
                base_valid,
            )
            if pon_active.any():
                padded_pon = torch.zeros_like(logits)
                padded_pon[:, V4_PON_ACTION_ID] = torch.where(
                    pon_active,
                    pon_delta,
                    torch.zeros_like(pon_delta),
                )
                logits = logits + padded_pon
        if self.wait_defense_adapter is not None:
            wd_delta, wd_active = self.wait_defense_adapter(
                batch,
                logits,
                base_valid,
            )
            if wd_active.any():
                padded_wd = torch.zeros_like(logits)
                padded_wd[:, :TILE_TYPE_COUNT] = torch.where(
                    wd_active,
                    wd_delta,
                    torch.zeros_like(wd_delta),
                )
                logits = logits + padded_wd
        if self.kan_adapter is None:
            return logits
        if batch.kan_adapter_features is None:
            raise ValueError("kan-enabled V4 actor requires kan adapter features")

        kan_type = (
            (batch.action_type == V4_ANKAN_TYPE)
            | (batch.action_type == V4_KAKAN_TYPE)
            | (batch.action_type == V4_DAIMINKAN_TYPE)
        )
        legal_hu = batch.action_legal & (
            (batch.action_type == V4_TSUMO_TYPE)
            | (batch.action_type == V4_RON_TYPE)
        )
        known_kan = batch.kan_adapter_features[..., 0] > 0.5
        kan_valid = (
            batch.action_legal
            & kan_type
            & known_kan
            & ~legal_hu.any(dim=1, keepdim=True)
        )
        if not kan_valid.any():
            return logits

        non_kan_valid = base_valid & ~kan_type
        rows_without_reference = kan_valid.any(dim=1) & ~non_kan_valid.any(dim=1)
        if rows_without_reference.any():
            raise ValueError("kan adapter requires a legal non-kan reference")
        reference = logits.masked_fill(~non_kan_valid, -torch.inf).amax(
            dim=1,
            keepdim=True,
        )
        delta = self.kan_adapter(
            action_state,
            actions,
            batch.kan_adapter_features,
        )
        kan_logits = reference.detach() + delta
        return torch.where(kan_valid, kan_logits, logits)

    def base_parameters(self):
        for name, parameter in self.named_parameters():
            if (
                not name.startswith("kan_adapter.")
                and not name.startswith("discard_adapter.")
                and not name.startswith("chongfeng_adapter.")
                and not name.startswith("defense_adapter.")
                and not name.startswith("early_discard_adapter.")
                and not name.startswith("pon_adapter.")
                and not name.startswith("wait_defense_adapter.")
            ):
                yield parameter

    def kan_adapter_parameters(self):
        if self.kan_adapter is not None:
            yield from self.kan_adapter.parameters()

    def discard_adapter_parameters(self):
        if self.discard_adapter is not None:
            yield from self.discard_adapter.parameters()

    def chongfeng_adapter_parameters(self):
        if self.chongfeng_adapter is not None:
            yield from self.chongfeng_adapter.parameters()

    def defense_adapter_parameters(self):
        if self.defense_adapter is not None:
            yield from self.defense_adapter.parameters()

    def early_discard_adapter_parameters(self):
        if self.early_discard_adapter is not None:
            yield from self.early_discard_adapter.parameters()

    def pon_adapter_parameters(self):
        if self.pon_adapter is not None:
            yield from self.pon_adapter.parameters()

    def wait_defense_adapter_parameters(self):
        if self.wait_defense_adapter is not None:
            yield from self.wait_defense_adapter.parameters()

    def set_base_trainable(self, trainable: bool) -> None:
        for parameter in self.base_parameters():
            parameter.requires_grad_(trainable)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def upgrade_v4_actor_with_kan_adapter(
    actor: V4Actor,
    *,
    feature_hidden_dim: int = 32,
    hidden_dim: int = 128,
    initial_delta: float = -4.0,
) -> V4Actor:
    if actor.config.kan_adapter_enabled:
        raise ValueError("V4 actor already has a kan adapter")
    config = replace(
        actor.config,
        kan_adapter_enabled=True,
        kan_adapter_feature_hidden_dim=feature_hidden_dim,
        kan_adapter_hidden_dim=hidden_dim,
        kan_adapter_initial_delta=initial_delta,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_discard_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 64,
    context_dim: int = 0,
) -> V4Actor:
    if actor.config.discard_adapter_enabled:
        raise ValueError("V4 actor already has a discard adapter")
    config = replace(
        actor.config,
        discard_adapter_enabled=True,
        discard_adapter_hidden_dim=hidden_dim,
        discard_adapter_context_dim=context_dim,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_chongfeng_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 48,
) -> V4Actor:
    if actor.config.chongfeng_adapter_enabled:
        raise ValueError("V4 actor already has a chongfeng adapter")
    config = replace(
        actor.config,
        chongfeng_adapter_enabled=True,
        chongfeng_adapter_hidden_dim=hidden_dim,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_defense_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 48,
) -> V4Actor:
    if actor.config.defense_adapter_enabled:
        raise ValueError("V4 actor already has a defense adapter")
    config = replace(
        actor.config,
        defense_adapter_enabled=True,
        defense_adapter_hidden_dim=hidden_dim,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_early_discard_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 48,
) -> V4Actor:
    if actor.config.early_discard_adapter_enabled:
        raise ValueError("V4 actor already has an early discard adapter")
    config = replace(
        actor.config,
        early_discard_adapter_enabled=True,
        early_discard_adapter_hidden_dim=hidden_dim,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_pon_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 48,
) -> V4Actor:
    if actor.config.pon_adapter_enabled:
        raise ValueError("V4 actor already has a pon adapter")
    config = replace(
        actor.config,
        pon_adapter_enabled=True,
        pon_adapter_hidden_dim=hidden_dim,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded


def upgrade_v4_actor_with_wait_defense_adapter(
    actor: V4Actor,
    *,
    hidden_dim: int = 64,
    p_min: float = 0.05,
    lam_ron: float = 18.0,
) -> V4Actor:
    if actor.config.wait_defense_adapter_enabled:
        raise ValueError("V4 actor already has a wait defense adapter")
    config = replace(
        actor.config,
        wait_defense_adapter_enabled=True,
        wait_defense_hidden_dim=hidden_dim,
        wait_defense_p_min=p_min,
        wait_defense_lam_ron=lam_ron,
    )
    reference = next(actor.parameters())
    upgraded = V4Actor(config).to(
        device=reference.device,
        dtype=reference.dtype,
    )
    upgraded_state = upgraded.state_dict()
    for name, value in actor.state_dict().items():
        if name not in upgraded_state or upgraded_state[name].shape != value.shape:
            raise ValueError(f"cannot preserve V4 actor parameter {name}")
        upgraded_state[name] = value.detach().clone()
    upgraded.load_state_dict(upgraded_state, strict=True)
    upgraded.train(actor.training)
    return upgraded
