from abc import ABC
from functools import partial
import multiprocessing
from typing import Any, Callable


import numpy as np
import stim
from tqdm import tqdm


type OperationId = int
type MeasurementId = int


class Loss:
    def __init__(self, target: int, probability: float) -> None:
        self.target = target
        self.probability = probability

    def __repr__(self):
        return str(("Loss", self.target, self.probability))


class AbstractCircuit(ABC):
    def __init__(self, nqubits: int) -> None:
        pass

    @property
    def max_measurement(self) -> int: ...

    def pauli_error(self, name: str, targets: list[int], probability: float): ...

    def loss(self, target: int, probability: float): ...

    def gate(self, name: str, targets: list[int]): ...

    def measure(self, name: str, target: int, args: int | None) -> MeasurementId: ...

    def tick(self): ...

    def pswap(self, i: int, j: int): ...

    def detector(self, measurement_operations: list[OperationId]): ...

    def observable(self, measurement_operations: list[OperationId], args: int): ...

    def random_loss_circuit(self, known_location=False) -> tuple[stim.Circuit, stim.DetectorErrorModel]: ...

    def sample_pauli_events(
        self,
        _: int,
        decoder: Callable[[stim.DetectorErrorModel, Any], int],
        num_of_pauli_events: int,
    ):
        sampling_circuit, dem = self.random_loss_circuit()
        circuit_sampler = sampling_circuit.compile_detector_sampler()
        syndromes, actual_observables = circuit_sampler.sample(
            shots=num_of_pauli_events, separate_observables=True
        )

        predictions = decoder(dem, syndromes)

        return np.sum(np.any(predictions != actual_observables, axis=1))

    def prepare_sample_loss_events(self): ...

    def sample_loss_events(
        self,
        decoder: Callable[[stim.DetectorErrorModel, Any], int],
        num_loss_events: int,
        num_of_pauli_events: int,
    ) -> tuple[int, int]:
        self.prepare_sample_loss_events()

        worker_function = partial(
            self.sample_pauli_events,
            decoder=decoder,
            num_of_pauli_events=num_of_pauli_events,
        )

        with multiprocessing.Pool() as pool:
            flips = list(
                tqdm(
                    pool.imap_unordered(worker_function, range(num_loss_events)),
                    total=num_loss_events,
                    desc="Sampling losses",
                    leave=False,
                )
            )

        return sum(flips), num_loss_events * num_of_pauli_events
