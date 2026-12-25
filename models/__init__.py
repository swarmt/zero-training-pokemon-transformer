"""Hand-written, zero-training PyTorch models for Pokemon Red."""

from models.battle_mlp import (
    GEN1_RAM_TYPE_TO_INDEX,
    GEN1_TYPE_CHART,
    GEN1_TYPE_IDS,
    TYPE_NAMES,
    BattleAction,
    BattleForwardOutput,
    BattleMLP,
    Gen1Type,
    ram_type_to_index,
)
from models.looped_bfs_transformer import (
    ACTION_DELTAS,
    ACTION_NAMES,
    Action,
    BFSForwardOutput,
    LoopedBFSTransformer,
    LoopedBFSTransformerBlock,
)
from models.looped_convnext_bfs import (
    LoopedConvBFS,
    LoopedConvBFSBlock,
    LoopedConvNeXtBFS,
    LoopedConvNeXtBFSBlock,
)
from models.unified_agent import (
    BUTTON_NAMES,
    GameButton,
    GoalMuxNet,
    ModeGateMLP,
    UnifiedForwardOutput,
    UnifiedZeroTrainPokemonNet,
)
from models.world_graph_bfs import (
    WorldGraphBFSBlock,
    WorldGraphBFSOutput,
    WorldGraphBFSTransformer,
    WorldGraphGNN,
    WorldGraphGNNBlock,
    WorldGraphGNNOutput,
)

__all__ = [
    "ACTION_DELTAS",
    "ACTION_NAMES",
    "BUTTON_NAMES",
    "GEN1_RAM_TYPE_TO_INDEX",
    "GEN1_TYPE_CHART",
    "GEN1_TYPE_IDS",
    "TYPE_NAMES",
    "Action",
    "BFSForwardOutput",
    "BattleAction",
    "BattleForwardOutput",
    "BattleMLP",
    "GameButton",
    "Gen1Type",
    "GoalMuxNet",
    "LoopedBFSTransformer",
    "LoopedBFSTransformerBlock",
    "LoopedConvBFS",
    "LoopedConvBFSBlock",
    "LoopedConvNeXtBFS",
    "LoopedConvNeXtBFSBlock",
    "ModeGateMLP",
    "UnifiedForwardOutput",
    "UnifiedZeroTrainPokemonNet",
    "WorldGraphBFSBlock",
    "WorldGraphBFSOutput",
    "WorldGraphBFSTransformer",
    "WorldGraphGNN",
    "WorldGraphGNNBlock",
    "WorldGraphGNNOutput",
    "ram_type_to_index",
]
