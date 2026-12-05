"""
Noisy (FakeTorino) versions of the five methods.

    combined : gate + readout error
    gate     : gate error only
    readout  : readout error only
    ideal    : no noise model, but still BackendEstimatorV2

Every run_* function takes (H, backend_name) and returns
    (energy, seconds, n_params, adapt_iters, termination)
"""
from __future__ import annotations

import heapq
import math
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import BackendEstimatorV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeTorino

from noiseless_methods import (  # noqa: F401  (shared, noise-independent)
    ADAPT_OPTIMIZER_MAXITER, BETA1, BETA2, MB_ITERS, SA_RUNS, SU2_MAXITER, SU2_REPS,
    _efficient_su2, create_initial_ansatz, momen_layer,
)

BACKEND_ORDER = ["combined", "gate", "readout", "ideal"]
_NOISE_KWARGS = {
    "combined": {},
    "gate": dict(gate_error=True, readout_error=False),
    "readout": dict(gate_error=False, readout_error=True),
    "ideal": dict(gate_error=False, readout_error=False),
}

_configs: dict = {}
_isa_cache: dict = {}


def get_backend_config(name):
    if name not in _configs:
        fake = FakeTorino()
        sim = AerSimulator.from_backend(fake, **_NOISE_KWARGS[name])
        sim.set_options(max_parallel_threads=1)  # one core per worker process
        _configs[name] = {
            "estimator": BackendEstimatorV2(backend=sim),
            "pass_manager": generate_preset_pass_manager(
                optimization_level=1, backend=fake, seed_transpiler=1234),
        }
    return _configs[name]


def reset_cache():
    """Drop cached transpiled circuits (call between trials to bound memory)."""
    _isa_cache.clear()


# ----- ISA / estimator plumbing (from the notebook) --------------------------
def to_isa_pub(circuit, observables, params, cfg):
    key = id(circuit)
    cached = _isa_cache.get(key)
    if cached is None or cached[0] is not circuit:
        cached = (circuit, cfg["pass_manager"].run(circuit))
        _isa_cache[key] = cached
    isa_circuit = cached[1]
    is_list = isinstance(observables, (list, tuple))
    obs_list = list(observables) if is_list else [observables]
    isa_obs = [(o if isinstance(o, SparsePauliOp) else SparsePauliOp(o)).apply_layout(isa_circuit.layout)
               for o in obs_list]
    return isa_circuit, (isa_obs if is_list else isa_obs[0]), params


def run_pub(circuit, observables, params, cfg):
    isa_c, isa_o, isa_p = to_isa_pub(circuit, observables, params, cfg)
    return cfg["estimator"].run([(isa_c, isa_o, isa_p)]).result()[0].data.evs


class ISAEstimator:
    """Wraps the backend estimator so qiskit_algorithms (ADAPT-VQE) sends ISA circuits."""

    def __init__(self, cfg):
        self.cfg = cfg

    def run(self, pubs):
        return self.cfg["estimator"].run([to_isa_pub(c, o, p, self.cfg) for c, o, p in pubs])


def cost_func(params, circuit, hamiltonian, cfg):
    return run_pub(circuit, hamiltonian, params, cfg)


def gradi(i, params, circuit, hamiltonian, cfg):
    delta = np.zeros(len(params))
    delta[i] = math.pi / 2
    grad = (cost_func(params + delta, circuit, hamiltonian, cfg)
            - cost_func(params - delta, circuit, hamiltonian, cfg)) / 2
    return grad[-1] if isinstance(grad, np.ndarray) else grad


# ----- Momentum methods -------------------------------------------------------
def MomentumBuilder(params, inds, ansatz, circuit, hamiltonian, cfg, beta1, beta2, iters=2):
    n = circuit.num_qubits
    M = np.zeros(len(params))
    currCirc = QuantumCircuit(n).compose(ansatz)
    observables = [hamiltonian]
    for it in range(iters):
        acc = []
        for i in range(len(params)):
            g = abs(gradi(i, params, currCirc, observables, cfg))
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


def simulated_annealing(optimization_runs, initial_params, circuit, observables, cfg):
    def evaluate(p):
        return run_pub(circuit, observables, p, cfg)[-1]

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


def momentum_sa_phased(params, inds, ansatz, circuit, H, cfg, beta1, beta2, iters, opt_runs):
    opt_ansatz, _ = MomentumBuilder(params, inds, ansatz, circuit, H, cfg, beta1, beta2, iters)
    init = np.random.uniform(-np.pi, np.pi, len(opt_ansatz.parameters))
    obs = [H]
    final = simulated_annealing(opt_runs, init, opt_ansatz, obs, cfg)
    return opt_ansatz, final, cost_func(final, opt_ansatz, obs, cfg)[-1]


def momentum_sa_merged(params, inds, ansatz, circuit, H, cfg, beta1, beta2, iters, opt_runs):
    n = circuit.num_qubits
    obs = [H]
    params = list(np.random.uniform(-np.pi, np.pi, len(params)))
    inds = list(inds)
    M = np.zeros(len(params))
    currCirc = QuantumCircuit(n).compose(ansatz)
    for it in range(iters):
        acc = []
        for i in range(len(params)):
            g = abs(gradi(i, np.array(params), currCirc, obs, cfg))
            M[i] = beta1 * M[i] + (1 - beta1) * g
            heapq.heappush(acc, (-M[i], inds[i]))
        keep = max(2, min(n // 2, len(acc)))
        layer, nparams, ninds = momen_layer(it, n, acc, keep=keep)
        params += nparams
        inds += ninds
        M = np.concatenate((M, np.zeros(len(nparams))))
        ansatz = ansatz.compose(layer)
        currCirc = circuit.compose(ansatz)
        params = list(simulated_annealing(opt_runs, np.array(params), currCirc, obs, cfg))
    circuit = circuit.compose(ansatz)
    return circuit, np.array(params), cost_func(np.array(params), circuit, obs, cfg)[-1]


# ----- run_* wrappers ---------------------------------------------------------
def run_momentum_builder(H, backend):
    cfg = get_backend_config(backend)
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, final = MomentumBuilder(params, inds, ansatz, QuantumCircuit(n), H, cfg, BETA1, BETA2, MB_ITERS)
    energy = float(run_pub(circ, [H], final, cfg)[-1])
    return energy, time.perf_counter() - t0, len(circ.parameters), None, None


def run_momentum_sa_phased(H, backend):
    cfg = get_backend_config(backend)
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, _, e = momentum_sa_phased(params, inds, ansatz, QuantumCircuit(n), H, cfg,
                                    BETA1, BETA2, MB_ITERS, SA_RUNS)
    return float(e), time.perf_counter() - t0, len(circ.parameters), None, None


def run_momentum_sa_merged(H, backend):
    cfg = get_backend_config(backend)
    t0 = time.perf_counter()
    n = H.num_qubits
    ansatz, params, inds = create_initial_ansatz(n)
    circ, _, e = momentum_sa_merged(params, inds, ansatz, QuantumCircuit(n), H, cfg,
                                    BETA1, BETA2, MB_ITERS, SA_RUNS)
    return float(e), time.perf_counter() - t0, len(circ.parameters), None, None


def run_efficient_su2(H, backend):
    from scipy.optimize import minimize
    cfg = get_backend_config(backend)
    t0 = time.perf_counter()
    circ = _efficient_su2(H.num_qubits, SU2_REPS)
    x0 = np.random.random(circ.num_parameters)

    def f(p):
        return float(np.asarray(cost_func(p, circ, H, cfg)).reshape(-1)[0])

    res = minimize(f, x0, method="SLSQP", options={"maxiter": SU2_MAXITER})
    # Re-evaluate the final point once so the reported energy isn't a lucky/unlucky sample
    return float(f(res.x)), time.perf_counter() - t0, circ.num_parameters, None, None


def run_adapt_vqe(H, backend):
    from AdaptVQE import build_reference_state, build_operator_pool, extract_result_metrics
    from qiskit_algorithms.minimum_eigensolvers import AdaptVQE, VQE
    from qiskit_algorithms.optimizers import SLSQP

    cfg = get_backend_config(backend)
    t0 = time.perf_counter()
    n = H.num_qubits
    solver = VQE(estimator=ISAEstimator(cfg), ansatz=QuantumCircuit(n),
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
    p = m.get("num_parameters")
    return (float(np.real(m["energy"])), elapsed, int(p) if p is not None else 0,
            m.get("num_iterations"), m.get("termination_criterion"))


METHODS = {
    "MomentumBuilder": run_momentum_builder,
    "MomentumSA_Phased": run_momentum_sa_phased,
    "MomentumSA_Merged": run_momentum_sa_merged,
    "EfficientSU2": run_efficient_su2,
    "ADAPT-VQE": run_adapt_vqe,
}
METHOD_ORDER = list(METHODS)
