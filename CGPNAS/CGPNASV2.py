"""
Runs the CGP-NASV2 search: NSGA-II evolves CGP-encoded CNN architectures for CIFAR-10,
minimizing two objectives, validation error and MACs (multiply-accumulate operations).
Each architecture is three CGP blocks joined by max-pooling layers. The final population
is pickled to Optimized_CGP_Results.pkl, which RunSolution.py loads to train a solution.
"""
from datetime import datetime
import pickle
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

# Import custom modules for the CGP model
from Evolution.CartesianCellSamplingW import CartesianCellGeneticProgrammingW
from Evolution.CartesianDefinitionW import CartesianGPConfigurationW
from Evolution.CrossoverCellCgpW import CrossoverCellCgpW
from Evolution.MutationCellCgpW import MutationCellCgpW
from Evolution.NnevaluationW import NNevalW


if __name__ == '__main__':
    # [PIPELINE STEP 1] Search configuration.
    # Configuration of functions and their arities for the CGP model.
    # Each CGP node applies one of these layer types (built in Evolution/CgpTonn_nW.py).
    FUNCTION_LIST = [
        'Concat', 'Sum', 'Bottleneck', 'FusedMBconv', 'MBconv',
        'SepConv', 'DiConv', 'Indentity', 'ResBlock',
        'ConvBlock', 'C1x7x7x1'
    ]
    # Number of inputs of each function: Concat and Sum merge two tensors, the rest take one
    ARITY_FUNCTIONS = [2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]


    def configure_cgp_layer(rows=10, cols=4, channels=(32, 64)):
        """
        Configures a single CGP layer with specified parameters.

        Args:
            rows (int): Number of rows in the CGP grid.
            cols (int): Number of columns in the CGP grid.
            channels (tuple): Channels to be used in the layer.

        Returns:
            CartesianGPConfigurationW: Configured CGP layer.
        """
        return CartesianGPConfigurationW(
            rows=rows,
            cols=cols,
            level_back=1,
            min_active_num=1,
            max_active_num=0,
            funcs=FUNCTION_LIST,
            funAry=ARITY_FUNCTIONS,
            channels=channels
        )

    # CGP configuration for each layer with different channel settings.
    # Each normal block is a 10 x 4 grid (40 nodes); deeper blocks may use more channels.
    Normal_Block_1 = configure_cgp_layer(rows=10, cols=4, channels=(32, 64))
    Normal_Block_2 = configure_cgp_layer(rows=10, cols=4, channels=(64, 128))
    Normal_Block_3 = configure_cgp_layer(rows=10, cols=4, channels=(128, 256))
    CONF_LAYERS = [Normal_Block_1, Normal_Block_2, Normal_Block_3]

    # CGP and NSGA-II configuration parameters
    n_weight = 2  # extra genes per node: kernel size and output channels
    # Real genes per block: (40 nodes + 1 output node) * (function + 2 inputs + 2 weights) = 205.
    # Used only to size the bounds xl/xu; crossover and mutation work on one block at a time.
    n_var = (Normal_Block_1.node_num + Normal_Block_1.out_num) * (Normal_Block_1.max_in_num + 1 + n_weight)
    n_gens = 20  # number of generations
    # [STRATEGY A] Training epochs per individual during the search (the proxy budget).
    # NNevalW passes it to CNNTrainW, whose cosine LR schedule adapts to this length.
    epochs = 1#36
    population_size = 3  # NSGA-II population size, also the number of children per generation
    batchsize=128
    # Start time for execution tracking
    start_time = datetime.now()
    print("Execution started at:", start_time)

    # Define model pool for reduction blocks
    model_pool = [1, 1]  # Defines reduction blocks between normal blocks
    normal_blocks = 3

    # Configure the NSGA-II algorithm with CGP settings.
    # Only sampling, crossover and mutation are custom. [PIPELINE STEP 3] parent selection
    # (binary tournament) and [PIPELINE STEP 10] survival (non-dominated sorting + crowding
    # distance) are pymoo's NSGA-II defaults (pymoo/algorithms/moo/nsga2.py).
    algorithm = NSGA2(
        pop_size=population_size,
        # [PIPELINE STEP 2] Random initial population
        sampling=CartesianCellGeneticProgrammingW(CONF_LAYERS, model_pool, N=normal_blocks, R=normal_blocks - 1),
        # [PIPELINE STEP 4] SBX crossover; prob = chance that a pair of parents is crossed
        crossover=CrossoverCellCgpW(eta=20, prob=0.9),
        # [PIPELINE STEP 5] Polynomial mutation
        mutation=MutationCellCgpW(prob=0.3, eta=15),
        eliminate_duplicates=False
    )

    # Dataset configuration for evaluation
    dataset_name = 'CIFAR-10'
    # [PIPELINE STEP 6] The "problem": it returns [error, MACs] for every individual.
    # [STRATEGY B] NNevalW also accepts `size` (percent of the training images used, default 80),
    # but CIFAR-10 ignores it today; see do_validation in Utils/BaseDataset.py.
    evaluation_problem = NNevalW(
        nvar_real=n_var,
        epochNum=epochs,
        dataimageset=dataset_name,
        batch_size=batchsize
    )

    # Run optimization using the CGP model evaluator.
    # [PIPELINE LOOP] minimize() runs the generations. Generation 1 samples and evaluates the
    # initial population; every later generation does
    #   selection -> crossover -> mutation -> evaluation (NNevalW._evaluate) -> survival.
    # [STRATEGY C] minimize() gives no access between those steps. CGPNASpeed.py shows the
    # equivalent ask/tell loop, the place to add per-generation logic.
    results = minimize(
        evaluation_problem,
        algorithm,
        ('n_gen', n_gens),
        save_history=True,
        verbose=True
    )

    # Save results to a file.
    # results.X holds the non-dominated architectures (CellCgpW objects) and results.F their [error, MACs].
    # [PIPELINE STEP 11] RunSolution.py loads this file and trains one of them from scratch.
    output_filename = "Optimized_CGP_Results.pkl"
    with open(output_filename, mode='wb') as file:
        pickle.dump(results, file)

    # Report execution times
    end_time = datetime.now()
    print("Execution ended at:", end_time)
    print("Total Duration:", end_time - start_time)
    print("Results saved in:", output_filename)
    print("Execution completed.")
