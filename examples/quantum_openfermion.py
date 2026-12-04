"""OpenFermion: load the H2 molecular Hamiltonian and diagonalise its qubit form.

Uses the precomputed H2 dataset bundled with OpenFermion so no chemistry
driver (Psi4/PySCF) is needed.

Run: python examples/quantum_openfermion.py
Requires: pip install 'complex-thinking[quantum]'
"""

from pathlib import Path

import numpy as np
import openfermion


def main() -> None:
    data_dir = Path(openfermion.__file__).parent / "testing" / "data"
    molecule_file = data_dir / "H2_sto-3g_singlet_0.7414.hdf5"
    if not molecule_file.exists():
        candidates = sorted(data_dir.glob("H2_sto-3g_singlet_*.hdf5"))
        if not candidates:
            raise SystemExit("No bundled H2 dataset found.")
        molecule_file = candidates[-1]

    molecule = openfermion.MolecularData(filename=str(molecule_file))
    molecule.load()
    qubit_operator = openfermion.jordan_wigner(molecule.get_molecular_hamiltonian())
    sparse = openfermion.get_sparse_operator(qubit_operator, n_qubits=molecule.n_qubits)
    eigenvalues = np.linalg.eigvalsh(sparse.toarray())
    print(f"molecule: {Path(molecule.filename).name}")
    print(f"n_qubits: {molecule.n_qubits}, qubit terms: {len(qubit_operator.terms)}")
    print(f"ground-state energy (Hartree): {eigenvalues[0]:.6f}")


if __name__ == "__main__":
    main()
