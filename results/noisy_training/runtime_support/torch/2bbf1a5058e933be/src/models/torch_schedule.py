"""Export the actual Qiskit gate schedule for the exact PyTorch channel engine."""

from src.models.circuits import build_malik_circuit, parameter_groups


def schedule(config):
    circuit = build_malik_circuit(config)
    inputs, weights = parameter_groups(circuit)
    operations = []
    for instruction in circuit.data:
        gate = instruction.operation
        row = {"gate": gate.name, "qubits": [circuit.find_bit(q).index for q in instruction.qubits]}
        if gate.name != "cx":
            expression = gate.params[0]
            if expression in weights:
                angle = {"kind": "weight", "index": weights.index(expression)}
            else:
                indices = [i for i, parameter in enumerate(inputs) if parameter in expression.parameters]
                if not indices:
                    raise ValueError("Unsupported constant input expression.")
                expected = inputs[indices[0]]
                for index in indices[1:]:
                    expected = expected * inputs[index]
                if expression != expected:
                    raise ValueError("Unsupported input expression.")
                angle = {"kind": "input", "indices": indices}
            row["angle"] = angle
        operations.append(row)
    return operations
