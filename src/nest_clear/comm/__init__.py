"""PLC 通信组件，衔接地址契约、Modbus 传输与握手。"""
from .contract import load_contract
from .client import PLCClient
from .handshake import Handshake
from .position import (
    DEFAULT_FINAL_CHECK_TOL_MM,
    DEFAULT_SETTLE_CONFIG,
    PositionSettleResult,
    PositionSettler,
    check_final_position,
    format_settle_diagnostic,
    read_stable_position,
    settle_params_from_config,
)
