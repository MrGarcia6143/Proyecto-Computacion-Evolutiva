"""
Mutation operator of CGP-NASV2: polynomial mutation on the real-valued genes of every block of
an architecture. A mutated gene moves to a nearby value in [0, 1), which after decoding may
change a node's function, the nodes feeding it, its kernel size or its channels.
"""
import copy
import numpy as np
from pymoo.core.mutation import Mutation
from pymoo.operators.repair.to_bound import set_to_bounds_if_outside_by_problem
from Evolution.CellCGPW import CellCgpW
from Evolution.GenCGPW import GenCgpW


class MutationCellCgpW(Mutation):
    """
    A custom mutation operator for Cell-based Cartesian Genetic Programming with weights (CellCgpW).
    This operator applies a polynomial mutation technique tailored for evolutionary algorithms.

    Attributes:
        eta (float): Distribution index controlling the mutation intensity.
        prob (float): Probability of mutation for each variable. If not specified, it defaults to 1/number of variables.
    """

    def __init__(self, eta, prob=None):
        """
        Initialize the mutation operator.

        Args:
            eta (float): Distribution index controlling mutation intensity.
            prob (float, optional): Probability of mutation for each variable. Defaults to None, which sets it to 1/number of variables.
        """
        super().__init__()
        self.eta = float(eta)  # larger eta -> smaller jumps
        # Used twice: here as the per-gene probability, and by pymoo's Mutation.do as the
        # probability that a child is mutated at all (0.3 in CGPNASV2.py).
        self.prob = float(prob) if prob is not None else None

    def mutation_base(self, X, problem, index):
        """
        Perform the base mutation operation on the given population.

        Args:
            X (ndarray): Population to mutate, with shape (number_of_matings, variables).
            problem (Problem): Problem definition, providing variable bounds.
            index (int): Index of the individual in the population to perform mutation on.

        Returns:
            ndarray: New population after mutation.
        """
        # n_matings = number of children, n_var = 1 (the CellCgpW object)
        n_matings, n_var = X.shape
        X_copy = copy.deepcopy(X)  # untouched children, used as templates
        X_t = np.zeros(shape=(n_matings, X[0, 0].n_var_size))  # real genes of block `index`

        # Convert individuals to real representation
        for i in range(n_matings):
            X[i, 0].individual[index].toReal()
            X_t[i, :] = X[i, 0].individual[index].realgene.flatten()
        X = X_t.astype(float)  # from here on X is numeric: (n_children, 205)

        Y = np.full(X.shape, np.inf)  # mutated real genes
        if self.prob is None:
            self.prob_var = 1.0 / n_var
        else:
            self.prob_var = self.prob  # per-gene mutation probability

        # Determine which variables will undergo mutation
        do_mutation = np.random.random(X.shape) < self.prob_var  # True where a gene mutates
        Y[:, :] = X

        # Problem bounds for mutation (only for the genes that mutate)
        xl = np.repeat(problem.xl[None, :], X.shape[0], axis=0)[do_mutation]
        xu = np.repeat(problem.xu[None, :], X.shape[0], axis=0)[do_mutation]
        X = X[do_mutation]  # 1-D array with only the genes that mutate

        # Calculate mutation parameters
        delta1 = (X - xl) / (xu - xl)  # normalized distance to the lower bound
        delta2 = (xu - X) / (xu - xl)  # normalized distance to the upper bound
        mut_pow = 1.0 / (self.eta + 1.0)
        rand = np.random.random(X.shape)  # one uniform number per mutating gene

        mask = rand <= 0.5  # these genes move down
        mask_not = np.logical_not(mask)  # these genes move up
        deltaq = np.zeros(X.shape)  # signed step, as a fraction of the range (xu - xl)

        # Apply polynomial mutation
        xy = 1.0 - delta1
        val = 2.0 * rand + (1.0 - 2.0 * rand) * (np.power(xy, (self.eta + 1.0)))
        d = np.power(val, mut_pow) - 1.0
        deltaq[mask] = d[mask]

        xy = 1.0 - delta2
        val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (np.power(xy, (self.eta + 1.0)))
        d = 1.0 - np.power(val, mut_pow)
        deltaq[mask_not] = d[mask_not]

        # Update mutated values
        _Y = X + deltaq * (xu - xl)  # new value of each mutating gene

        # Ensure values stay within bounds
        _Y[_Y < xl] = xl[_Y < xl]
        _Y[_Y > xu] = xu[_Y > xu]

        Y[do_mutation] = _Y
        Y = set_to_bounds_if_outside_by_problem(problem, Y)

        # Reconstruct individuals with updated genetic data
        X_ori = np.full(X_copy.shape, None)  # mutated children as CellCgpW objects
        shapeX = X_copy[0, 0].individual[index].realgene.shape  # (41, 5)

        for k in range(Y.shape[0]):
            X_ori[k, 0] = copy.deepcopy(X_copy[k, 0])
            X_ori[k, 0].individual[index] = GenCgpW(
                X_copy[k, 0].conf_net[index],
                np.copy(Y[k].reshape(shapeX)),
                weights=X_copy[k, 0].individual[index].weightcolums
            )
            X_ori[k, 0].individual[index].to_int_cgp()  # real genes -> integer genes

        return X_ori

    def _do(self, problem, X, **kwargs):
        """
        Execute the mutation operation on the given population.

        Args:
            problem (Problem): Problem definition, providing variable bounds.
            X (ndarray): Population to mutate.

        Returns:
            ndarray: Updated population after mutation.
        """
        # [PIPELINE STEP 5] Mutation. pymoo calls this on the children produced by crossover;
        # X has shape (n_children, 1). Each block is mutated independently.
        X_temp = copy.deepcopy(X)  # mutated children, updated one block at a time

        for i in range(X[0, 0].normal):
            X_temp = self.mutation_base(X_temp, problem, i)

        return X_temp


