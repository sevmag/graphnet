"""Implementation of IceMix.

This method was a solution submitted to the IceCube - Neutrinos in Deep Ice
Kaggle competition.

Solution by DrHB: https://github.com/DrHB/icecube-2nd-place
"""

import torch
import torch._dynamo
import torch.nn as nn
from typing import Set, Dict, Any, List, Optional, Sequence, Callable

from graphnet.models.components.attention_blocks import (
    Block_rel,
    Block,
)
from graphnet.models.components.embedding import (
    DirectionalSpacetimeEncoder,
    SpacetimeDistance,
    SpacetimeEncoder,
)
from graphnet.models.transformer.inputs import (
    FourierSchema,
    build_fourier_tokenizer,
    embed_pulses,
    resolve_coordinates,
)
from graphnet.models.gnn.dynedge import DynEdge
from graphnet.models.gnn.gnn import GNN
from graphnet.models.utils import array_to_sequence

from torch_geometric.utils import to_dense_batch
from torch_geometric.data import Data
from torch import Tensor


class DeepIce(GNN):
    """DeepIce model."""

    def __init__(
        self,
        hidden_dim: int = 384,
        mlp_ratio: int = 4,
        seq_length: int = 192,
        depth: int = 12,
        head_size: int = 32,
        depth_rel: int = 4,
        n_rel: int = 1,
        scaled_emb: bool = False,
        include_dynedge: bool = False,
        dynedge_args: Optional[Dict[str, Any]] = None,
        n_features: int = 6,
        rel_pos_encoder: str = "epjc",
        rel_pos_kwargs: Optional[Dict[str, Any]] = None,
        medium_key: Optional[str] = None,
        use_nested_attention: bool = False,
        qk_norm: bool = False,
        rel_qk_norm: bool = False,
        use_attn_bias: bool = True,
        use_activation_bias: bool = True,
        alibi_bias: bool = False,
        spacetime_time_scale: float = 3e4 / 500 * 3e-1,
        spacetime_scale: float = 1024.0,
        spacetime_n_freq: float = 10000.0,
        spacetime_clip: float = 4.0,
        fourier_schema: Optional[FourierSchema] = None,
        input_feature_names: Optional[List[str]] = None,
        compile_blocks: bool = False,
        rel_attention: str = "dense",
        q_tile: int = 64,
        tiled_checkpoint: bool = True,
        pooling: str = "cls",
        fourier_mlp_dim: Optional[int] = None,
        fourier_kwargs: Optional[Dict[str, Any]] = None,
        spacetime_features: Optional[Sequence[str]] = None,
        unpadded: bool = False,
    ):
        """Construct `DeepIce`.

        Args:
            hidden_dim: The latent feature dimension.
            mlp_ratio: Mlp expansion ratio of FourierEncoderEPJC and
                Transformer.
            seq_length: The base feature dimension.
            depth: The depth of the transformer.
            head_size: The size of the attention heads.
            depth_rel: The depth of the relative transformer.
            n_rel: The number of relative transformer layers to use.
            scaled_emb: Whether to scale the sinusoidal positional embeddings.
            include_dynedge: If True, pulse-level predictions from `DynEdge`
                will be added as features to the model.
            dynedge_args: Initialization arguments for DynEdge. If not
                provided, DynEdge will be initialized with the original Kaggle
                Competition settings. If `include_dynedge` is False, this
                argument have no impact.
            n_features: The number of features in the input data.
            rel_pos_encoder: The pairwise encoder feeding the relative
                attention blocks. "epjc" embeds the spacetime interval of
                each pair, as in the EPJ-C publication, through a
                `SpacetimeEncoder` whose `spacetime_*` arguments default to
                the publication's constants. "directional" embeds range,
                time difference, interval and direction separately; see
                `DirectionalSpacetimeEncoder`.
            rel_pos_kwargs: Arguments for the directional encoder, on top of
                `seq_length=head_size` and the `spacetime_*` arguments.
            medium_key: Graph attribute holding each event's medium index,
                for a directional encoder built with `n_media > 1`. Without
                it every event is treated as medium 0.
            use_nested_attention: Run the plain blocks on jagged
                `NestedTensor`s, dropping all compute on padding. The
                relative blocks are unaffected: their bias needs padding.
            qk_norm: Per-head RMSNorm on queries and keys in the plain
                blocks, bounding the growth of the attention logits.
            rel_qk_norm: The same normalisation in the relative blocks. Its
                own switch because it adds parameters to them, which a
                checkpoint trained with `qk_norm` alone does not hold.
            use_attn_bias: Add the spacetime bias to the relative blocks'
                pre-softmax logits, as `<q_i, R_ij>`.
            use_activation_bias: Add it to their post-softmax output, as
                `sum_j P_ij R_ij`. Independent of `use_attn_bias`, but one
                of the two is required: attention without the bias belongs
                in the plain `depth` blocks.
            alibi_bias: Scale the raw signed four-distance by a learned
                per-head slope instead of embedding it per pair. Being
                query-independent, the `[L, L]` term is then a closed form of
                the coordinates rather than an `[L, L, C]` tensor. Disables
                the activation bias, which has no scalar analogue. Only with
                `rel_pos_encoder="epjc"`.
            spacetime_time_scale: `t_scale * c / pos_scale` for the
                `Detector` in use. The default is the IceCube value; pass 1.0
                with `NuBenchSpacetimeDetector`.
            spacetime_scale: Multiplier on the four-distance before its
                sinusoidal ladder. With `spacetime_n_freq` it sets the band
                of separations the bias resolves: wavelengths from
                `2 * pi / spacetime_scale` up, in the normalised length unit.
            spacetime_n_freq: Span of that ladder.
            spacetime_clip: Bound on the four-distance before embedding.
            fourier_schema: `{feature name: multiplier}` or
                `{feature name: (multiplier, n_freq)}` for the columns to
                embed, resolved against `input_feature_names`. Unset, the
                encoder is `FourierEncoderEPJC` with its fixed layout.
            input_feature_names: Input column names, in order. Required with
                `fourier_schema` and `spacetime_features`.
            compile_blocks: Compile the block stack as one graph. No effect
                on numerics.
            rel_attention: How the relative blocks build their spacetime
                bias. `"dense"` materialises the whole `[B, L, L, C]` tensor;
                `"tiled"` builds it one band of query rows at a time, which
                bounds peak memory at `q_tile * L` without changing the
                result. Note that tiling bounds memory, not compute: the
                padded pairs are still formed and then masked. `"flash"`
                runs a fused Triton kernel that rebuilds the pair features
                inside each attention tile, so the tensor never exists. The
                three are the same function. The kernel has the EPJC
                spacetime band compiled in, so `"flash"` needs the
                `flash_spacetime` package, a GPU, `rel_pos_encoder="epjc"`
                on the default `spacetime_*` values and no `alibi_bias`.
            q_tile: Query rows per band when `rel_attention="tiled"`.
            tiled_checkpoint: Recompute each band in the backward pass. Without
                it autograd retains every band, which sums to the dense tensor
                the tiling exists to avoid, so it only saves memory in training
                when this is set.
            pooling: How the per-pulse embeddings become the one event
                vector the task head reads. `"cls"` prepends a learned token
                to the plain blocks and returns its output; `"mean"` averages
                the real pulses and runs no extra token, so the model then
                has no `cls_token` parameter. A state dict that carries one
                still loads under `"mean"`, with the token ignored; one
                without it does not load under `"cls"`.
            fourier_mlp_dim: Hidden width of the projection that turns the
                concatenated sinusoidal features into `hidden_dim`. Unset, it
                is the concatenation's own width, which makes that one square
                layer the largest tensor in the model by a wide margin --
                over half its parameters for the reduced configuration. This
                is pure width: unlike `seq_length` it carries no spectral
                meaning, so narrowing it trades capacity without moving any
                sinusoidal band.
            fourier_kwargs: Further arguments of `FourierEncoder`: `n_freq`,
                `add_sequence_length` and `phase_dtype`. Only with
                `fourier_schema`.
            spacetime_features: Names of the x, y, z and time features, in
                that order, resolved against `input_feature_names`: the
                columns the spacetime bias takes its interval from. Unset,
                they are columns 0-3.
            unpadded: Run the whole model on packed sequences, so nothing is
                padded to the batch maximum and event length is unbounded --
                `max_pulses` can be dropped rather than raised. Requires the
                fused relative attention, the only path that takes sequence
                boundaries instead of a mask, and mean pooling, the only
                readout defined without a prepended token.
        """
        if rel_attention not in ("dense", "tiled", "flash"):
            raise ValueError(
                f"rel_attention must be 'dense', 'tiled' or 'flash', "
                f"got {rel_attention!r}"
            )
        super().__init__(seq_length, hidden_dim)
        fourier_out_dim = hidden_dim // 2 if include_dynedge else hidden_dim
        self.fourier_ext, self.fourier_mlp = build_fourier_tokenizer(
            seq_length=seq_length,
            output_dim=fourier_out_dim,
            scaled=scaled_emb,
            n_features=n_features,
            fourier_schema=fourier_schema,
            input_feature_names=input_feature_names,
            mlp_dim=fourier_mlp_dim,
            fourier_kwargs=fourier_kwargs,
        )
        spacetime_columns = resolve_coordinates(
            spacetime_features,
            input_feature_names,
            "spacetime_features",
            default=(0, 1, 2, 3),
        )
        self.rel_pos: nn.Module
        if rel_pos_encoder == "epjc":
            if rel_pos_kwargs or medium_key is not None:
                raise ValueError(
                    "rel_pos_kwargs and medium_key apply only to the "
                    "directional encoder"
                )
            self.rel_pos = (
                SpacetimeDistance(
                    clip=spacetime_clip,
                    columns=spacetime_columns,
                    time_scale=spacetime_time_scale,
                )
                if alibi_bias
                else SpacetimeEncoder(
                    head_size,
                    columns=spacetime_columns,
                    time_scale=spacetime_time_scale,
                    scale=spacetime_scale,
                    clip=spacetime_clip,
                    n_freq=spacetime_n_freq,
                )
            )
        elif rel_pos_encoder == "directional":
            if alibi_bias:
                raise ValueError(
                    "alibi_bias reads a scalar per pair; the directional "
                    "encoder produces a feature vector"
                )
            self.rel_pos = DirectionalSpacetimeEncoder(
                **{
                    "seq_length": head_size,
                    "columns": spacetime_columns,
                    "time_scale": spacetime_time_scale,
                    "scale": spacetime_scale,
                    "clip": spacetime_clip,
                    "n_freq": spacetime_n_freq,
                    **(rel_pos_kwargs or {}),
                }
            )
        else:
            raise ValueError(
                f"Unknown rel_pos_encoder {rel_pos_encoder!r}; expected "
                "'epjc' or 'directional'"
            )
        self.medium_key = medium_key
        if rel_attention == "tiled" and rel_pos_encoder != "epjc":
            raise ValueError(
                "rel_attention='tiled' needs an encoder with forward_tiled; "
                "the directional encoder has none"
            )
        if rel_attention == "tiled" and alibi_bias:
            # The tiled path contracts a per-pair feature vector with the
            # query; ALiBi's bias is a scalar per pair and is consumed by
            # a different code path, so the two cannot be combined.
            raise ValueError("rel_attention='tiled' cannot use alibi_bias")
        if rel_attention == "flash":
            if spacetime_columns != (0, 1, 2, 3):
                raise ValueError(
                    "rel_attention='flash' reads (x, y, z, t) from columns "
                    f"0-3, but spacetime_features puts them at "
                    f"{spacetime_columns}"
                )
            self._check_flash_config(
                rel_pos_encoder,
                alibi_bias,
                spacetime_time_scale=spacetime_time_scale,
                spacetime_scale=spacetime_scale,
                spacetime_clip=spacetime_clip,
                spacetime_n_freq=spacetime_n_freq,
            )
        self.sandwich = nn.ModuleList(
            [
                Block_rel(
                    input_dim=hidden_dim,
                    num_heads=hidden_dim // head_size,
                    use_attn_bias=use_attn_bias,
                    use_activation_bias=use_activation_bias,
                    alibi=alibi_bias,
                    qk_norm=rel_qk_norm,
                )
                for _ in range(depth_rel)
            ]
        )
        if pooling not in ("cls", "mean"):
            raise ValueError(
                f"pooling must be 'cls' or 'mean', got {pooling!r}"
            )
        self.pooling = pooling
        if pooling == "cls":
            self.cls_token = nn.Linear(hidden_dim, 1, bias=False)
        self.blocks = nn.ModuleList(
            [
                Block(
                    input_dim=hidden_dim,
                    num_heads=hidden_dim // head_size,
                    mlp_ratio=mlp_ratio,
                    drop_path=0.0 * (i / max(depth - 1, 1)),
                    init_values=1,
                    qk_norm=qk_norm,
                )
                for i in range(depth)
            ]
        )
        if unpadded and (rel_attention != "flash" or pooling != "mean"):
            raise ValueError(
                "unpadded needs rel_attention='flash' and pooling='mean'; "
                f"got {rel_attention!r} and {pooling!r}"
            )
        if unpadded and include_dynedge:
            raise ValueError("unpadded cannot pad a DynEdge feature block")
        self.unpadded = unpadded
        self.n_rel = n_rel

        if include_dynedge and dynedge_args is None:
            self.warning_once("Running with default DynEdge settings")
            self.dyn_edge = DynEdge(
                nb_inputs=9,
                nb_neighbours=9,
                post_processing_layer_sizes=[336, hidden_dim // 2],
                dynedge_layer_sizes=[
                    (128, 256),
                    (336, 256),
                    (336, 256),
                    (336, 256),
                ],
                global_pooling_schemes=None,
                activation_layer="gelu",
                add_norm_layer=True,
                skip_readout=True,
            )
        elif include_dynedge and not (dynedge_args is None):
            self.dyn_edge = DynEdge(**dynedge_args)

        self.include_dynedge = include_dynedge
        self.rel_attention = rel_attention
        self.q_tile = q_tile
        self.tiled_checkpoint = tiled_checkpoint
        self.use_nested_attention = use_nested_attention
        self._blocks_fn: Callable[..., Tensor] = self._run_blocks
        if compile_blocks:
            # DDP's graph splitting loses the jagged tensor's dynamic-shape
            # symbol and fails to compile (KeyError: s0).
            torch._dynamo.config.optimize_ddp = False
            # A single shape-polymorphic graph. Otherwise a longer-than-ever
            # batch recompiles on only the ranks that saw it, and the next
            # all-reduce deadlocks.
            self._blocks_fn = torch.compile(self._run_blocks, dynamic=True)

    @torch.jit.ignore
    def no_weight_decay(self) -> Set:
        """Name the parameters weight decay should skip: the class token."""
        return {"cls_token"} if self.pooling == "cls" else set()

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        """Load this module's entries, ignoring a class token it lacks.

        A state dict written by a model pooled by `"cls"` carries the
        token. Under mean pooling it has no counterpart here, and strict
        loading would reject an otherwise complete set of weights.
        """
        if self.pooling == "mean":
            state_dict.pop(prefix + "cls_token.weight", None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _check_flash_config(
        rel_pos_encoder: str, alibi_bias: bool, **band: float
    ) -> None:
        """Refuse a flash configuration the fused kernel cannot reproduce.

        The kernel rebuilds the EPJC pair embedding from the raw coordinates
        with the spacetime band compiled in, so a model built on another
        encoder or band would train against a bias it never asked for.
        `band` holds the `spacetime_*` constructor arguments by name.
        """
        if rel_pos_encoder != "epjc" or alibi_bias:
            raise ValueError(
                "rel_attention='flash' rebuilds the EPJC per-pair embedding "
                "inside the kernel, so it needs rel_pos_encoder='epjc' and "
                "no alibi_bias"
            )
        # Optional dependency: only the flash path needs the package, so
        # every other configuration must stay buildable without it.
        try:
            from flash_spacetime import (
                SINEMB_CLIP,
                SINEMB_INPUT_SCALE,
                SINEMB_N_FREQ,
                TIME_SCALE,
            )
        except ImportError as err:
            raise ImportError(
                "rel_attention='flash' needs the flash_spacetime package"
            ) from err
        shipped = {
            "spacetime_time_scale": TIME_SCALE,
            "spacetime_scale": SINEMB_INPUT_SCALE,
            "spacetime_clip": SINEMB_CLIP,
            "spacetime_n_freq": SINEMB_N_FREQ,
        }
        off = {name: got for name, got in band.items() if got != shipped[name]}
        if off:
            raise ValueError(
                "rel_attention='flash' compiles the spacetime band in, so it "
                f"needs the shipped values {shipped}; got {off}"
            )

    @staticmethod
    def _additive_mask(keep: Tensor, dtype: torch.dtype) -> Tensor:
        """Turn a boolean keep-mask into the additive mask attention takes.

        The mask must carry the dtype of the activations it will be added
        to: attention reads a float mask as data, and a mismatched one is
        silently misread rather than promoted.
        """
        attn_mask = torch.zeros(keep.shape, device=keep.device, dtype=dtype)
        attn_mask[~keep] = -torch.inf
        return attn_mask

    def _run_rel_blocks(
        self,
        x: Tensor,
        x0: Tensor,
        attn_mask: Tensor,
        seq_length: Tensor,
        medium: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply the relative-attention stack over padded sequences.

        Only the leading `n_rel` blocks receive the spacetime bias. With no
        relative blocks the O(len^2) bias is never built, as nothing would
        consume it. `seq_length` holds each event's unpadded length, read
        only by the flash path; `medium` is each event's medium index, read
        only by the directional encoder.
        """
        if not self.sandwich:
            return x
        if self.rel_attention == "flash":
            # The fused kernel recomputes the pair features per tile, so it
            # needs the raw coordinates and the unpadded lengths rather than
            # a materialised bias or a padding mask.
            for i, blk in enumerate(self.sandwich):
                x = blk.forward_flash(
                    x, x0, seq_length, self.rel_pos, use_bias=i < self.n_rel
                )
            return x
        tiled = self.rel_attention == "tiled"
        if tiled:
            # the relative blocks build the bias one query tile at a time
            rel_pos_bias = None
        elif isinstance(self.rel_pos, DirectionalSpacetimeEncoder):
            rel_pos_bias = self.rel_pos(x0, medium)
        else:
            rel_pos_bias = self.rel_pos(x0)
        for i, blk in enumerate(self.sandwich):
            if tiled and i < self.n_rel:
                x = blk.forward_tiled(
                    x,
                    self.rel_pos,
                    x0,
                    key_padding_mask=attn_mask,
                    q_tile=self.q_tile,
                    use_checkpoint=self.tiled_checkpoint and self.training,
                )
            else:
                x = blk(x, attn_mask, rel_pos_bias)
            if i + 1 == self.n_rel:
                rel_pos_bias = None
        return x

    def _run_rel_blocks_packed(
        self, x: Tensor, x0: Tensor, offsets: Tensor
    ) -> Tensor:
        """Apply the relative-attention stack to packed tokens.

        `x` is `[T, D]` and `x0` the `[T, F]` pulses they were embedded
        from, the events back to back with `offsets` (`[B + 1]`) between
        them. Only the fused kernel has a packed form: a materialised bias
        is a padded `[B, L, L, C]` tensor by construction.
        """
        if not self.sandwich:
            return x
        if self.rel_attention != "flash":
            raise ValueError(
                "packed relative blocks need rel_attention='flash', got "
                f"{self.rel_attention!r}"
            )
        for i, blk in enumerate(self.sandwich):
            x = blk.forward_flash_varlen(
                x, x0, offsets, self.rel_pos, use_bias=i < self.n_rel
            )
        return x

    def _forward_unpadded(self, data: Data) -> Tensor:
        """Forward on packed sequences, padding nothing at any stage."""
        cu = data.ptr
        seq_length = cu.diff()
        x0 = data.x
        v = embed_pulses(
            self.fourier_ext,
            self.fourier_mlp,
            torch.nested.nested_tensor_from_jagged(x0, cu),
            seq_length,
        ).values()
        v = self._run_rel_blocks_packed(v, x0, cu)
        x = self._blocks_fn(
            torch.nested.nested_tensor_from_jagged(
                v, cu, min_seqlen=1, max_seqlen=int(seq_length.max())
            )
        )
        return self._mean_pool(x.values(), data.batch, seq_length)

    def _to_nested_with_cls(
        self, x: Tensor, batch_idx: Tensor, seq_length: Tensor
    ) -> Tensor:
        """Repack padded `x` as a jagged `NestedTensor`, prepending `cls`.

        Indexing is arithmetic on `batch_idx` rather than boolean masks,
        which would force a host sync every step.
        """
        batch_size, max_len, num_features = x.shape
        n_pulses = batch_idx.shape[0]
        offsets = torch.zeros(
            batch_size + 1, dtype=torch.long, device=x.device
        )
        offsets[1:] = torch.cumsum(seq_length + 1, dim=0)
        # Position of each pulse within its event.
        pos = torch.arange(n_pulses, device=x.device) - (
            offsets[batch_idx] - batch_idx
        )
        values = x.new_empty((n_pulses + batch_size, num_features))
        # Under autocast `x` may be half precision while the parameter is
        # fp32; CUDA index_put requires matching dtypes.
        values[offsets[:-1]] = self.cls_token.weight.to(values.dtype)
        values[offsets[batch_idx] + 1 + pos] = x.reshape(-1, num_features)[
            batch_idx * max_len + pos
        ]
        # The fused varlen kernels need max_seqlen; `x` is padded to the
        # longest event, so `max_len` is exact.
        return torch.nested.nested_tensor_from_jagged(
            values,
            offsets,
            min_seqlen=1,
            max_seqlen=max_len + 1,
        )

    def _to_nested(
        self, x: Tensor, batch_idx: Tensor, seq_length: Tensor
    ) -> Tensor:
        """Repack padded `x` as a jagged `NestedTensor`.

        Indexing is arithmetic on `batch_idx` rather than boolean masks,
        which would force a host sync every step.
        """
        _, max_len, num_features = x.shape
        offsets = torch.zeros(
            seq_length.shape[0] + 1, dtype=torch.long, device=x.device
        )
        offsets[1:] = torch.cumsum(seq_length, dim=0)
        # Position of each pulse within its event.
        pos = (
            torch.arange(batch_idx.shape[0], device=x.device)
            - offsets[batch_idx]
        )
        values = x.reshape(-1, num_features)[batch_idx * max_len + pos]
        # The fused varlen kernels need max_seqlen; `x` is padded to the
        # longest event, so `max_len` is exact.
        return torch.nested.nested_tensor_from_jagged(
            values,
            offsets,
            min_seqlen=1,
            max_seqlen=max_len,
        )

    @staticmethod
    def _mean_pool(
        values: Tensor, batch_idx: Tensor, seq_length: Tensor
    ) -> Tensor:
        """Average each event's rows of a packed `[N, D]` buffer.

        `index_add_` rather than a boolean gather, which would force a host
        sync every step. The accumulation is float32 whatever the autocast
        dtype: a bfloat16 sum over hundreds of pulses loses several bits to
        rounding.
        """
        total = torch.zeros(
            seq_length.shape[0],
            values.shape[-1],
            dtype=torch.float32,
            device=values.device,
        )
        total.index_add_(0, batch_idx, values.float())
        return (total / seq_length.unsqueeze(-1)).to(values.dtype)

    def forward(self, data: Data) -> Tensor:
        """Apply learnable forward pass."""
        if self.unpadded:
            return self._forward_unpadded(data)
        x0, mask, seq_length = array_to_sequence(
            data.x, data.batch, padding_value=0
        )
        assert mask is not None
        x = embed_pulses(self.fourier_ext, self.fourier_mlp, x0, seq_length)
        if self.include_dynedge:
            graph, _ = to_dense_batch(self.dyn_edge(data), data.batch)
            x = torch.cat([x, graph], 2)

        medium = (
            data[self.medium_key].reshape(-1).long()
            if self.medium_key is not None
            else None
        )
        x = self._run_rel_blocks(
            x, x0, self._additive_mask(mask, x.dtype), seq_length, medium
        )

        if self.use_nested_attention:
            if self.pooling == "mean":
                x = self._blocks_fn(self._to_nested(x, data.batch, seq_length))
                return self._mean_pool(x.values(), data.batch, seq_length)
            x = self._blocks_fn(
                self._to_nested_with_cls(x, data.batch, seq_length)
            )
            # each event's cls output sits at its sequence start
            return x.values()[x.offsets()[:-1]]

        if self.pooling == "mean":
            x = self._blocks_fn(x, self._additive_mask(mask, x.dtype))
            # float32 accumulation: a bfloat16 sum over hundreds of pulses
            # loses several bits to rounding.
            total = (x * mask.unsqueeze(-1)).sum(1, dtype=torch.float32)
            return (total / seq_length.unsqueeze(-1)).to(x.dtype)

        cls_token = self.cls_token.weight.unsqueeze(0).expand(
            mask.shape[0], -1, -1
        )
        keep = torch.cat([mask.new_ones((mask.shape[0], 1)), mask], 1)
        x = self._blocks_fn(
            torch.cat([cls_token, x], 1),
            self._additive_mask(keep, x.dtype),
        )
        return x[:, 0]

    def _run_blocks(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Apply the plain transformer block stack.

        One method so the whole stack compiles as a single graph. Jagged
        input runs on the dense value buffer, with the seqlen metadata
        read once here rather than per block.
        """
        if x.is_nested:
            offsets = x.offsets()
            min_seqlen = x._get_min_seqlen()
            max_seqlen = x._get_max_seqlen()
            values = x.values()
            for blk in self.blocks:
                values = blk.forward_jagged(
                    values,
                    offsets,
                    min_seqlen,
                    max_seqlen,
                )
            return torch.nested.nested_tensor_from_jagged(
                values, offsets, min_seqlen=min_seqlen, max_seqlen=max_seqlen
            )
        for blk in self.blocks:
            x = blk(x, None, key_padding_mask)
        return x
