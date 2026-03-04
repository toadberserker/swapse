from typing import Any
import numpy as np
import pymatching
import stim
from abstract import AbstractCircuit, OperationId
from default import Default

import sinter
from stimbposd import BPOSD, config

__all__ = [
    "AbstractCircuit",
    "Fast",
    "Heralded",
    "Default",
    "Harvard",
    "OperationId",
]

SIMULATORS = {
    "fast": Fast,
    "default": Default,
    "harvard": Harvard,
    "heralded": Heralded,
}


def available_simulators() -> list[str]:
    return list(SIMULATORS.keys())


def available_decoders() -> list[str]:
    return list(DECODER.keys())


DECODER = {}


def _register_decoder(function):
    name = function.__name__
    DECODER[name.split("_")[0]] = function
    return function


@_register_decoder
def pymatching_decoder(dem: stim.DetectorErrorModel, syndromes: Any) -> Any:
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return matcher.decode_batch(syndromes)


@_register_decoder
def stupid_decoder(dem: stim.DetectorErrorModel, syndromes: Any) -> Any:
    return np.zeros((syndromes.shape[0], dem.num_observables))


@_register_decoder
def unionfind_decoder(dem: stim.DetectorErrorModel, syndromes: Any) -> Any:
    return sinter.predict_observables(
        dem=dem, dets=syndromes, decoder="hypergraph_union_find"
    )


@_register_decoder
def bposd_decoder(
    dem: stim.DetectorErrorModel,
    syndromes: Any,
    *,
    max_bp_iters: int = config.DEFAULT_MAX_BP_ITERS,
    osd_orders: int = config.DEFAULT_OSD_ORDER,
) -> Any:
    decoder = BPOSD(dem, max_bp_iters=max_bp_iters, osd_order=osd_orders)
    return decoder.decode_batch(syndromes)
