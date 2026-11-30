import random


class StabilizerSimulator:
    """Aaronson-Gottesman stabilizer tableau simulator with human-readable inspection & trace data."""

    def __init__(self, n_qubits: int, seed: int | None = None, trace: bool = False):
        self.n = n_qubits
        self.rng = random.Random(seed)
        self.trace = trace
        self.history: list[str] = []

        # Rows 0..n-1: destabilizers; Rows n..2n-1: stabilizers; Row 2n: scratch row
        size = 2 * n_qubits + 1
        self.x = [[0] * n_qubits for _ in range(size)]
        self.z = [[0] * n_qubits for _ in range(size)]
        self.r = [0] * size

        for i in range(n_qubits):
            self.x[i][i] = 1
            self.z[n_qubits + i][i] = 1

        self._record(f"INIT |0...0> ({n_qubits} qubits)")

    def _record(self, message: str) -> None:
        self.history.append(message)
        if self.trace:
            print(f"[TRACE] {message}")

    @staticmethod
    def _pauli_char(x_bit: int, z_bit: int) -> str:
        if x_bit == 0 and z_bit == 0:
            return "I"
        if x_bit == 1 and z_bit == 0:
            return "X"
        if x_bit == 1 and z_bit == 1:
            return "Y"
        return "Z"

    def row_to_pauli_str(self, row_idx: int) -> str:
        """Convert tableau row `row_idx` into a readable Pauli string like '+XZI' or '-IZ'."""
        sign = "-" if self.r[row_idx] else "+"
        ops = "".join(self._pauli_char(self.x[row_idx][q], self.z[row_idx][q]) for q in range(self.n))
        return f"{sign}{ops}"

    def snapshot(self) -> dict[str, list[str]]:
        """Return structured lists of destabilizer and stabilizer generator strings."""
        return {
            "destabilizers": [self.row_to_pauli_str(i) for i in range(self.n)],
            "stabilizers": [self.row_to_pauli_str(self.n + i) for i in range(self.n)],
        }

    def print_tableau(self, label: str = "") -> None:
        """Print a readable table of current destabilizer and stabilizer generators."""
        header = f"--- Tableau ({label}) ---" if label else "--- Tableau ---"
        print(header)
        for i in range(self.n):
            print(f"  destab[{i}] = {self.row_to_pauli_str(i):<{self.n + 2}}  |  stab[{i}] = {self.row_to_pauli_str(self.n + i)}")

    @staticmethod
    def _g(x1: int, z1: int, x2: int, z2: int) -> int:
        if x1 == 0 and z1 == 0:
            return 0
        if x1 == 1 and z1 == 1:
            return z2 - x2
        if x1 == 1 and z1 == 0:
            return z2 * (2 * x2 - 1)
        return x2 * (1 - 2 * z2)

    def _rowsum(self, target: int, source: int) -> None:
        phase_sum = 2 * self.r[target] + 2 * self.r[source]
        for q in range(self.n):
            phase_sum += self._g(self.x[source][q], self.z[source][q], self.x[target][q], self.z[target][q])
            self.x[target][q] ^= self.x[source][q]
            self.z[target][q] ^= self.z[source][q]
        self.r[target] = 1 if (phase_sum % 4) == 2 else 0

    def _copy_row(self, dst: int, src: int) -> None:
        self.x[dst] = self.x[src][:]
        self.z[dst] = self.z[src][:]
        self.r[dst] = self.r[src]

    def h(self, q: int) -> None:
        for i in range(2 * self.n):
            if self.x[i][q] and self.z[i][q]:
                self.r[i] ^= 1
            self.x[i][q], self.z[i][q] = self.z[i][q], self.x[i][q]
        self._record(f"H(q={q}) -> stabs: {self.snapshot()['stabilizers']}")

    def s(self, q: int) -> None:
        for i in range(2 * self.n):
            if self.x[i][q] and self.z[i][q]:
                self.r[i] ^= 1
            self.z[i][q] ^= self.x[i][q]
        self._record(f"S(q={q}) -> stabs: {self.snapshot()['stabilizers']}")

    def s_dag(self, q: int) -> None:
        for i in range(2 * self.n):
            if self.x[i][q] and not self.z[i][q]:
                self.r[i] ^= 1
            self.z[i][q] ^= self.x[i][q]
        self._record(f"S†(q={q}) -> stabs: {self.snapshot()['stabilizers']}")

    def cnot(self, ctrl: int, tgt: int) -> None:
        for i in range(2 * self.n):
            xc, zc = self.x[i][ctrl], self.z[i][ctrl]
            xt, zt = self.x[i][tgt], self.z[i][tgt]
            self.r[i] ^= xc & zt & (xt ^ zc ^ 1)
            self.x[i][tgt] = xt ^ xc
            self.z[i][ctrl] = zc ^ zt
        self._record(f"CNOT(ctrl={ctrl}, tgt={tgt}) -> stabs: {self.snapshot()['stabilizers']}")

    def measure_z(self, q: int) -> int:
        n = self.n
        anticommuting_stab = None
        for p in range(n, 2 * n):
            if self.x[p][q] == 1:
                anticommuting_stab = p
                break

        if anticommuting_stab is not None:
            p = anticommuting_stab
            for i in range(2 * n):
                if i != p and self.x[i][q] == 1:
                    self._rowsum(i, p)
            self._copy_row(p - n, p)
            self.x[p] = [0] * n
            self.z[p] = [0] * n
            self.z[p][q] = 1
            outcome = self.rng.randint(0, 1)
            self.r[p] = outcome
            self._record(f"MEAS_Z(q={q}) = {outcome} [RANDOM collapse; stab[{p - n}] -> {self.row_to_pauli_str(p)}]")
            return outcome

        scratch = 2 * n
        self.x[scratch] = [0] * n
        self.z[scratch] = [0] * n
        self.r[scratch] = 0
        for i in range(n):
            if self.x[n + i][q] == 1:
                self._rowsum(scratch, i)
        outcome = self.r[scratch] & 1
        self._record(f"MEAS_Z(q={q}) = {outcome} [DETERMINISTIC parity; stabs unchanged]")
        return outcome

    def measure(self, q: int, basis: str = "Z") -> int:
        basis = basis.upper()
        if basis == "Z":
            return self.measure_z(q)
        if basis == "X":
            self.h(q)
            out = self.measure_z(q)
            self.h(q)
            self._record(f"MEAS_X(q={q}) = {out}")
            return out
        if basis == "Y":
            self.s_dag(q)
            self.h(q)
            out = self.measure_z(q)
            self.h(q)
            self.s(q)
            self._record(f"MEAS_Y(q={q}) = {out}")
            return out
        raise ValueError(f"Unsupported Pauli basis: {basis}")


if __name__ == "__main__":
    sim = StabilizerSimulator(n_qubits=2, seed=42, trace=True)
    sim.print_tableau("initial |00>")

    sim.h(0)
    sim.cnot(0, 1)
    sim.print_tableau("Bell state |Phi+>")

    m0 = sim.measure(0, basis="Z")
    sim.print_tableau("after measuring q0")

    m1 = sim.measure(1, basis="Z")
    sim.print_tableau("after measuring q1")

    print(f"\nFinal Z-measurements: q0={m0}, q1={m1}")
    print("\nFull step log:")
    for step_num, entry in enumerate(sim.history, start=1):
        print(f"  {step_num:02d}. {entry}")
