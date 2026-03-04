from collections import defaultdict
from typing import Any, TypeAlias
import stim
import random
from dataclasses import dataclass
from typing import Optional, Iterable

import numpy as np
from tqdm import tqdm

from abstract import (
    AbstractCircuit,
    Loss,
    MeasurementId,
    OperationId,
)


Operation: TypeAlias = tuple[str, list[int | stim.GateTarget] | None, Any]
Conditioned_dem: TypeAlias = tuple[stim.DetectorErrorModel, float]


class Gate:
    def __init__(self, operation: str, targets: list[int] | None) -> None:
        if targets is not None:
            assert len(targets) <= 2, "Please split targets for Gate object"
        self.operation = operation
        self.targets = targets

    def __repr__(self):
        return str(("Gate", self.operation, self.targets))

    def to_stim(self):
        if self.targets is None:
            return (self.operation, set(), None)  # For tick operation

        elif self.operation.startswith("classical"):
            name = self.operation.replace("classical", "")
            return (name, [stim.target_rec(self.targets[0]), self.targets[1]], None)

        return (self.operation, [i for i in self.targets], None)


class PauliError:
    def __init__(self, error: str, targets: list[int], probability: float) -> None:
        assert len(targets) <= 2, "Please split targets for each error"
        self.error = error
        self.targets = targets
        self.probability = probability

    def __repr__(self):
        return str(("Pauli Error", self.error, self.targets, self.probability))

    def to_stim(self):
        return (self.error, [i for i in self.targets], self.probability)


class Measurement:
    def __init__(
        self,
        operation: str,
        target: int,
        measurement_id: MeasurementId,
        args: int | None,
    ) -> None:
        assert operation.startswith("M"), "Not valid measurement operation"
        self.operation = operation
        self.target = target
        self.measurementId = measurement_id
        self.args = args

    def __repr__(self):
        return str(
            ("Measurement", self.operation, self.target, self.measurementId, self.args)
        )

    def to_stim(self):
        if self.operation == "MPAD":
            return (self.operation, [self.args], None)
        return (self.operation, [self.target], self.args)


class Detector:
    def __init__(self, relative_measurement_ids: list[int]) -> None:
        self.measurements = relative_measurement_ids

    def __repr__(self):
        return str(("Detector", self.measurements))

    def to_stim(self, args: Any = None):
        return ("DETECTOR", [stim.target_rec(i) for i in self.measurements], args)


class Observable:
    def __init__(self, relative_measurement_ids: list[int], args: int) -> None:
        self.measurements = relative_measurement_ids
        self.args = args

    def __repr__(self):
        return str(("Observable", self.measurements, self.args))

    def to_stim(self):
        return (
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(i) for i in self.measurements],
            self.args,
        )


def merge_dems(
    dems_with_conditional_prob: list[Conditioned_dem],
) -> stim.DetectorErrorModel:
    # Map: frozenset(targets) -> merged probability
    errors: dict[tuple, float] = {}

    # Unique detector / logical_observable instructions:
    # (type, targets_tuple, args_tuple)
    detectors_and_observables: list[tuple[str, tuple, tuple[float, ...]]] = []

    for cur_dem, prob in dems_with_conditional_prob:
        for inst in cur_dem:
            # --- IMPORTANT: skip non-instruction things (e.g. DemRepeatBlock) ---
            if not isinstance(inst, stim.DemInstruction):
                continue

            if inst.type == "error":
                args = inst.args_copy()  # [p_error]
                p_error = args[0]
                targets = tuple(inst.targets_copy())

                if targets in errors:  # use "in" on dict
                    errors[targets] += p_error * prob
                else:
                    errors[targets] = p_error * prob

            else:
                # Only detector / logical_observable
                ins_type = inst.type
                t = tuple(inst.targets_copy())
                arg = tuple(inst.args_copy())

                key = (ins_type, t, arg)
                if key not in detectors_and_observables:  # use "in" on list
                    detectors_and_observables.append(key)

    # Build merged DEM
    new_dem = stim.DetectorErrorModel()

    # 1) Add merged errors
    for targets_fs, p_total in errors.items():
        if p_total <= 0:
            continue  # optional: skip zero-prob errors
        new_dem.append("error", [p_total], list(targets_fs))

    # 2) Add detectors / logical_observables (first-seen order)
    for ins_type, t, arg in detectors_and_observables:
        new_dem.append(ins_type, list(arg), list(t))

    return new_dem


Circuit_repr: TypeAlias = list[
    Gate | Measurement | PauliError | Detector | Observable | Loss
]


def circuit_to_stim(
    circuit: list[Gate | Measurement | PauliError | Detector | Observable],
):
    stim_circuit = stim.Circuit()
    k = 0
    for op in range(len(circuit)):
        current_operation = circuit[op]
        name, targets, args = current_operation.to_stim()
        if isinstance(current_operation, Measurement):
            k += 1
        #        print(name, targets, args)
        stim_circuit.append(name, targets, args)  # type: ignore[arg-type]

    #    print( stim_circuit)

    return stim_circuit


class Default(AbstractCircuit):
    def __init__(self, nqubits: int) -> None:
        self.nqubits = nqubits
        self._MaxMeasurementId = 0

        # Potential qubit loss on each qubit, qubit -> list of loss
        self._loss_handlers: dict[int, list[OperationId]] = defaultdict(list)

        # Gates, measurements, detector, obersvable, loss, and Pauli errors in the circuit
        self._master_circuit: Circuit_repr = []

        # Qubit mapping to support physical swap
        self._mapping: list[int] = list(range(nqubits))

        # List of all possible losses
        self._all_potential_losses: list[OperationId] = list()

        # Measurement -> Loss flag
        self._measurement_to_loss: dict[OperationId, list[OperationId]] = defaultdict(
            list
        )

        # List of loss that enforce the condition that each qubit can only lost once before reset
        self._loss_sampling_list: list[list[OperationId]] = list()

        # Base Detector error model for each loss flags
        self._flags_to_dem: dict[OperationId, stim.DetectorErrorModel] = dict()

    @property
    def max_measurement(self):
        return self._MaxMeasurementId

    def pswap(self, i: int, j: int):
        """Physically swap qubit **i** and **j**"""
        self._mapping[i], self._mapping[j] = self._mapping[j], self._mapping[i]

    def loss(self, target: int, probability: float):
        physical_target = self._mapping[target]
        loss = Loss(physical_target, probability)
        handler = len(self._master_circuit)
        self._loss_handlers[physical_target].append(handler)
        self._master_circuit.append(loss)
        self._all_potential_losses.append(handler)

    def tick(self):
        self._master_circuit.append(Gate("Tick", None))

    def gate(self, name: str, targets: list[int]):
        # Make sure it's not a measurement
        assert not name.startswith("M"), (
            f"Gate {name} is a measurement, use .measure method"
        )

        assert not (name == "Detector" or name == "OBSERVABLE_INCLUDE"), (
            f"{name} instruction need to use .detector_or_observable method"
        )

        targets = [self._mapping[target] for target in targets]
        gate = Gate(name, targets)

        if name.startswith("R"):
            for target in targets:
                if len(self._loss_handlers[target]) > 0:
                    self._loss_sampling_list.append(self._loss_handlers[target].copy())
                self._loss_handlers[target].clear()

        self._master_circuit.append(gate)

    def measure(self, name: str, target: int, args: int | None):
        """Measure a qubit in a certain basis with given **name** and **target**"""

        assert name.startswith("M"), f"Gate {name} is not a valid measurement"

        target = self._mapping[target]
        handler = len(self._master_circuit)
        measurement = Measurement(name, target, self._MaxMeasurementId, args)
        self._MaxMeasurementId += 1

        loss_on_qubits = self._loss_handlers[target]
        self._measurement_to_loss[handler].extend(loss_on_qubits)

        self._master_circuit.append(measurement)

        if len(self._loss_handlers[target]) > 0:
            self._loss_sampling_list.append(self._loss_handlers[target].copy())
        # Since this is a measurement, it could detect loss and reset it
        self._loss_handlers[target].clear()

        return handler

    def pauli_error(self, name: str, targets: list[int], probability: float):
        targets = [self._mapping[target] for target in targets]
        pauli_error = PauliError(name, targets, probability)
        self._master_circuit.append(pauli_error)

    def detector(self, measurement_operations: list[OperationId]):
        measurement_ids = []
        for m in measurement_operations:
            op = self._master_circuit[m]
            assert isinstance(op, Measurement), "Detector only accept measurements"
            measurement_ids.append(op.measurementId - self._MaxMeasurementId)

        detector = Detector(measurement_ids)
        self._master_circuit.append(detector)

    def observable(self, measurement_operations: list[OperationId], args: int):
        measurement_ids = []
        for m in measurement_operations:
            op = self._master_circuit[m]
            assert isinstance(op, Measurement), "Observable only accept measurements"
            measurement_ids.append(op.measurementId - self._MaxMeasurementId)

        observable = Observable(measurement_ids, args)
        self._master_circuit.append(observable)

    def sample_loss_locations(self) -> list[OperationId]:
        sampled_loss = []
        for losses in self._loss_sampling_list:
            for loss_id in losses:
                loss = self._master_circuit[loss_id]
                assert isinstance(loss, Loss), (
                    "sampling list contain object other than Loss()"
                )
                if random.random() < loss.probability:
                    sampled_loss.append(loss_id)
                    break

        return sampled_loss

    def construct_circuit_instance_under_loss(
        self,
        sampled_losses: list[OperationId],
        gate_remove_if_loss: bool = True,
        insert_depolarize_noise_for_loss: bool = False,
        pad_if_loss=0,
    ) -> tuple[
        list[Gate | Measurement | PauliError | Detector | Observable], set[OperationId]
    ]:
        loss_ids = set(sampled_losses)
        loss_flags = set()
        circuit_instance = list()
        qubit_loss_status = {i: False for i in range(self.nqubits)}  # True for loss

        for opID in range(len(self._master_circuit)):
            operation = self._master_circuit[opID]
            if isinstance(operation, Loss):
                if opID in loss_ids:
                    target = operation.target
                    qubit_loss_status[target] = True

                    if insert_depolarize_noise_for_loss:
                        circuit_instance.append(
                            PauliError("DEPOLARIZE1", [target], 0.75)
                        )

            elif isinstance(operation, PauliError):
                circuit_instance.append(operation)

            elif isinstance(operation, Gate):
                if operation.targets is None:
                    circuit_instance.append(operation)
                    continue

                # targets=[self._mapping[q] for q in operation.targets]
                targets = operation.targets
                affected_by_loss = any([qubit_loss_status[q] for q in targets])
                if operation.operation.startswith("R"):
                    for target in targets:
                        qubit_loss_status[target] = False
                    circuit_instance.append(operation)

                elif not (affected_by_loss and gate_remove_if_loss):
                    circuit_instance.append(operation)

            elif isinstance(operation, Measurement):
                # target=self._mapping[operation.target]
                target = operation.target
                if qubit_loss_status[target] and gate_remove_if_loss:
                    circuit_instance.append(
                        Measurement(
                            "MPAD", target, operation.measurementId, pad_if_loss
                        )
                    )
                    loss_flags.add(opID)

                else:
                    circuit_instance.append(operation)

                qubit_loss_status[target] = False

            else:
                circuit_instance.append(operation)

        return circuit_instance, loss_flags

    def construct_dem_single_loss_flag(
        self, loss_flag: OperationId, pad_if_loss: int, decompose_errors: bool
    ):
        dem_with_conditional_probability = []
        probability_sum = 0
        for lossID in self._measurement_to_loss[loss_flag]:
            loss = self._master_circuit[lossID]
            assert isinstance(loss, Loss)
            probability_sum += loss.probability
            circuit_under_single_loss, _ = self.construct_circuit_instance_under_loss(
                [lossID],
                gate_remove_if_loss=False,
                insert_depolarize_noise_for_loss=True,
                pad_if_loss=pad_if_loss,
            )
            circuit_under_single_loss = circuit_to_stim(circuit_under_single_loss)
            dem = circuit_under_single_loss.detector_error_model(
                decompose_errors=decompose_errors,
                ignore_decomposition_failures=True,
            )
            dem_with_conditional_probability.append([dem, loss.probability])

        for i in range(len(dem_with_conditional_probability)):
            dem_with_conditional_probability[i][1] /= probability_sum
            dem_with_conditional_probability[i] = tuple(
                dem_with_conditional_probability[i]
            )

        combined_dem = merge_dems(dem_with_conditional_probability)

        return loss_flag, combined_dem

    def construct_base_dems(self, decompose_errors=True, pad_if_loss: int = 0):
        if len(self._flags_to_dem) == 0:
            base_line_circuit, _ = self.construct_circuit_instance_under_loss(
                [],
                gate_remove_if_loss=False,
                insert_depolarize_noise_for_loss=True,
                pad_if_loss=pad_if_loss,
            )
            base_line_circuit = circuit_to_stim(base_line_circuit)
            #        print(base_line_circuit.diagram())
            base_dem = base_line_circuit.detector_error_model(
                decompose_errors=decompose_errors, ignore_decomposition_failures=True
            )
            self._flags_to_dem[-1] = base_dem
            #        print("Base dem")
            #        print(base_dem)
            #        print()

            for loss_flag in tqdm(
                self._measurement_to_loss.keys(), desc="Generate base DEMs", leave=False
            ):
                dem_with_conditional_probability = []
                probability_sum = 0
                for lossID in self._measurement_to_loss[loss_flag]:
                    loss = self._master_circuit[lossID]
                    assert isinstance(loss, Loss)
                    probability_sum += loss.probability
                    circuit_under_single_loss, _ = (
                        self.construct_circuit_instance_under_loss(
                            [lossID],
                            gate_remove_if_loss=False,
                            insert_depolarize_noise_for_loss=True,
                            pad_if_loss=pad_if_loss,
                        )
                    )
                    circuit_under_single_loss = circuit_to_stim(
                        circuit_under_single_loss
                    )
                    #                print("Circuit under single loss")
                    #                print(circuit_under_single_loss.diagram())
                    #                print()
                    dem = circuit_under_single_loss.detector_error_model(
                        decompose_errors=decompose_errors
                    )
                    dem_with_conditional_probability.append([dem, loss.probability])

                for i in range(len(dem_with_conditional_probability)):
                    dem_with_conditional_probability[i][1] /= probability_sum
                    dem_with_conditional_probability[i] = tuple(
                        dem_with_conditional_probability[i]
                    )

                combined_dem = merge_dems(dem_with_conditional_probability)
                self._flags_to_dem[loss_flag] = combined_dem

    def construct_dem(self, loss_flags: set[OperationId]):
        if len(loss_flags) == 0:
            return self._flags_to_dem[-1]

        base_dems = []
        for flag in loss_flags:
            base_dem = self._flags_to_dem[flag]
            base_dems.append((base_dem, 1 / len(loss_flags)))

        dem = merge_dems(base_dems)

        return dem

    def construct_sampled_circuit_with_dem(
        self, sampled_losses: list[OperationId], pad_if_loss: int = 0
    ):
        sampled_circuit, loss_flags = self.construct_circuit_instance_under_loss(
            sampled_losses,
            gate_remove_if_loss=True,
            insert_depolarize_noise_for_loss=False,
            pad_if_loss=pad_if_loss,
        )
        sampled_circuit = circuit_to_stim(sampled_circuit)
        dem = self.construct_dem(loss_flags)

        return sampled_circuit, dem

    def random_loss_circuit(
        self, known_location=False
    ) -> tuple[stim.Circuit, stim.DetectorErrorModel]:
        loss_locations = self.sample_loss_locations()
        loss_circuit, dem = self.construct_sampled_circuit_with_dem(loss_locations)

        return loss_circuit, dem

    def prepare_sample_loss_events(self):
        self.construct_base_dems()
