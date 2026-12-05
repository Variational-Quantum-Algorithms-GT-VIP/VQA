"""
Noiseless ports of the five methods we want to test

Everything runs on StatevectorEstimator, which is exact (noiseless).
Every run_* function returns: (energy, seconds, n_params, adapt_iters, termination)
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.primitives import StatevectorEstimator

BETA1, BETA2 = 0.9, 0.99
MB_ITERS = 3
SA_RUNS = 500
ADAPT_OPTIMIZER_MAXITER = 100
SU2_REPS = 1       
SU2_MAXITER = 100     # matches slsqp(maxiter=200) in the Testing notebook

# ----- estimator (one per process) -------------------------------------------
_estimator = None


def _est():
    global _estimator
    if _estimator is None:
        _estimator = StatevectorEstimator()
    return _estimator


def run_pub(circuit, observables, params):
    return _est().run([(circuit, observables, params)]).result()[0].data.evs


def cost_func(params, circuit, hamiltonian):
    return run_pub(circuit, hamiltonian, params)


def gradi(i, params, circuit, hamiltonian):
    delta = np.zeros(len(params))
    delta[i] = math.pi / 2
    costp = cost_func(params + delta, circuit, hamiltonian)
    costm = cost_func(params - delta, circuit, hamiltonian)
    grad = (costp - costm) / 2
    return grad[-1] if isinstance(grad, np.ndarray) else grad


# Momentum Builder Methods
def momen_layer(it, n, momentum, radius=1, keep=2):
    lay = QuantumCircuit(n)
    params, inds = [], []

    for i in range(min(keep, len(momentum))):
        _, ind = heapq.heappop(momentum)
        lay.rx(Parameter(f"it{it}_q{i}"), ind)
        params.append(1)
        inds.append(ind)

        for r in range(1, radius + 1):
            if ind + r < n:
                lay.cx(ind, ind + r)
            if ind - r >= 0:
                lay.cx(ind, ind - r)

    return lay, params, inds


def MomentumBuilder(params, inds, ansatz, circuit, hamiltonian, beta1, beta2, iters=2):
    n = circuit.num_qubits
    M = np.zeros(len(params))
    currCirc = QuantumCircuit(n).compose(ansatz)
    observables = [hamiltonian]

    for it in range(iters):
        acc = []

        for i in range(len(params)):
            g = abs(gradi(i, params, currCirc, observables))
            M[i] = beta1 * M[i] + (1 - beta1) * g
            heapq.heappush(acc, (-M[i], inds[i]))

        keep = max(2, min(n // 2, len(acc)))
        layer, nparams, ninds = momen_layer(it, n, acc, keep=keep)
        params = params + nparams
        inds = inds + ninds
        M = np.concatenate((M, np.zeros(len(nparams))))
        ansatz = ansatz.compose(layer)
        currCirc = circuit.compose(ansatz)

    return circuit.compose(ansatz), np.asarray(params, dtype=float)


def simulated_annealing(optimization_runs, initial_params, circuit, observables):
    def evaluate(p):
        return run_pub(circuit, observables, p)[-1]

    current = np.array(initial_params)
    current_E = evaluate(current)
    best, best_E = current.copy(), current_E

    for i in range(optimization_runs):
        T = 2.0 * (0.01 / 2.0) ** (i / optimization_runs)
        proposal = current + np.random.normal(0, 0.3 * T, len(current))
        proposal_E = evaluate(proposal)

        if proposal_E < current_E or np.random.random() < np.exp(-(proposal_E - current_E) / T):
            current, current_E = proposal, proposal_E

            if current_E < best_E:
                best, best_E = current.copy(), current_E
                
    return best


def momentum_sa_phased(params, inds, ansatz, circuit, H, beta1, beta2, iters, opt_runs):
    opt_ansatz, _ = MomentumBuilder(params, inds, ansatz, circuit, H, beta1, beta2, iters)
    init = np.random.uniform(-np.pi, np.pi, len(opt_ansatz.parameters))
    obs = [H]
    final = simulated_annealing(opt_runs, init, opt_ansatz, obs)
    return opt_ansatz, final, cost_func(final, opt_ansatz, obs)[-1]


def momentum_sa_merged(params, inds, ansatz, circuit, H, beta1, beta2, iters, opt_runs):
    n = circuit.num_qubits
    obs = [H]
    params = list(np.random.uniform(-np.pi, np.pi, len(params)))
    inds = list(inds)
    M = np.zeros(len(params))
    currCirc = QuantumCircuit(n).compose(ansatz)
    for it in range(iters):
        acc = []
        for i in range(len(params)):
            g = abs(gradi(i, np.array(params), currCirc, obs))
            M[i] = beta1 * M[i] + (1 - beta1) * g
            heapq.heappush(acc, (-M[i], inds[i]))
        keep = max(2, min(n // 2, len(acc)))
        layer, nparams, ninds = momen_layer(it, n, acc, keep=keep)
        params += nparams
        inds += ninds
        M = np.concatenate((M, np.zeros(len(nparams))))
        ansatz = ansatz.compose(layer)
        currCirc = circuit.compose(ansatz)
        params = list(simulated_annealing(opt_runs, np.array(params), currCirc, obs))
    circuit = circuit.compose(ansatz)
    return circuit, np.array(params), cost_func(np.array(params), circuit, obs)[-1]


def create_initial_ansatz(n):
    qc = QuantumCircuit(n)
    theta = ParameterVector("theta", n)
    for i in range(n):
        qc.rx(theta[i], i)
    return qc, list(np.random.uniform(-0.5, 0.5, n)), list(range(n))


# ----- run_* wrappers (uniform return signature) ------------------------------
def run_momentum_builder(H):
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, final = MomentumBuilder(params, inds, ansatz, QuantumCircuit(n), H, BETA1, BETA2, MB_ITERS)
    energy = float(cost_func(final, circ, [H])[-1])
    return energy, time.perf_counter() - t0, len(circ.parameters), None, None


def run_momentum_sa_phased(H):
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, _, energy = momentum_sa_phased(params, inds, ansatz, QuantumCircuit(n), H,
                                         BETA1, BETA2, MB_ITERS, SA_RUNS)
    return float(energy), time.perf_counter() - t0, len(circ.parameters), None, None


def run_momentum_sa_merged(H):
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, _, energy = momentum_sa_merged(params, inds, ansatz, QuantumCircuit(n), H,
                                         BETA1, BETA2, MB_ITERS, SA_RUNS)
    return float(energy), time.perf_counter() - t0, len(circ.parameters), None, None


def _efficient_su2(n, reps):
    try:  # qiskit >= 2.1
        from qiskit.circuit.library import efficient_su2
        return efficient_su2(n, reps=reps)
    except ImportError:
        from qiskit.circuit.library import EfficientSU2
        return EfficientSU2(n, reps=reps)


def run_efficient_su2(H):
    """Fixed EfficientSU2 ansatz + SLSQP (matches the Testing notebook's setup)."""
    from scipy.optimize import minimize
    t0 = time.perf_counter()
    circ = _efficient_su2(H.num_qubits, SU2_REPS)
    x0 = np.random.random(circ.num_parameters)

    def f(p):
        return float(np.asarray(cost_func(p, circ, H)).reshape(-1)[0])

    res = minimize(f, x0, method="SLSQP", options={"maxiter": SU2_MAXITER})
    return float(res.fun), time.perf_counter() - t0, circ.num_parameters, None, None


def run_adapt_vqe(H):
    # Imported lazily so the other methods don't need these packages.
    from AdaptVQE import build_reference_state, build_operator_pool, extract_result_metrics
    from qiskit_algorithms.minimum_eigensolvers import AdaptVQE, VQE
    from qiskit_algorithms.optimizers import SLSQP

    t0 = time.perf_counter()
    n = H.num_qubits
    solver = VQE(estimator=StatevectorEstimator(), ansatz=QuantumCircuit(n),
                 optimizer=SLSQP(maxiter=ADAPT_OPTIMIZER_MAXITER))
    adapt = AdaptVQE(
        solver=solver,
        operators=list(build_operator_pool(n)),
        gradient_threshold=1e-6,
        eigenvalue_threshold=1e-8,
        max_iterations=max(12, n),
        initial_state=build_reference_state(n, angle=1.0),
    )
    result = adapt.compute_minimum_eigenvalue(H)
    elapsed = time.perf_counter() - t0
    m = extract_result_metrics(result)
    params = m.get("num_parameters")
    return (float(np.real(m["energy"])), elapsed, int(params) if params is not None else 0,
            m.get("num_iterations"), m.get("termination_criterion"))


METHODS = {
    "MomentumBuilder": run_momentum_builder,
    "MomentumSA_Phased": run_momentum_sa_phased,
    "MomentumSA_Merged": run_momentum_sa_merged,
    "EfficientSU2": run_efficient_su2,
    "ADAPT-VQE": run_adapt_vqe,
}
# Order used for SLURM_PROCID -> method mapping
METHOD_ORDER = list(METHODS)