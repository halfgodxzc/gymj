from dataclasses import dataclass, replace

import torch
from torch import nn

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
V4_ACTOR_ARCHITECTURE_VERSION = V4_KAN_ADAPTER_ARCHITECTURE_VERSION
DISCARD_ADAPTER_FEATURE_DIM = 28
CHONGFENG_ADAPTER_FEATURE_DIM = 20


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


def v4_actor_architecture_version(config: V4ActorConfig) -> int:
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
