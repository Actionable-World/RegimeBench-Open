"""Pluggable asset-class benchmark track registry."""

from regimebench.schemas import TrackId
from regimebench.tracks.base import BuiltWindowSample, TrackSpec
from regimebench.tracks.commodities_fx import (
    COMMODITIES_FX_TRACK_SPEC,
    build_commodities_fx_samples,
)
from regimebench.tracks.crypto_24x7 import CRYPTO_TRACK_SPEC, build_crypto_samples
from regimebench.tracks.micro import DEFAULT_MICRO_THRESHOLDS, build_intraday_track_samples
from regimebench.tracks.tokenized_equities import (
    TOKENIZED_STOCKS_TRACK_SPEC,
    build_tokenized_stock_samples,
)

TRACK_REGISTRY: dict[TrackId, TrackSpec] = {
    "crypto-24x7": CRYPTO_TRACK_SPEC,
    "tokenized-stocks": TOKENIZED_STOCKS_TRACK_SPEC,
    "commodities-fx": COMMODITIES_FX_TRACK_SPEC,
}

__all__ = [
    "COMMODITIES_FX_TRACK_SPEC",
    "CRYPTO_TRACK_SPEC",
    "DEFAULT_MICRO_THRESHOLDS",
    "TOKENIZED_STOCKS_TRACK_SPEC",
    "TRACK_REGISTRY",
    "BuiltWindowSample",
    "TrackSpec",
    "build_commodities_fx_samples",
    "build_crypto_samples",
    "build_intraday_track_samples",
    "build_tokenized_stock_samples",
]
