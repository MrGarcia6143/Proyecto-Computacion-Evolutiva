"""
Defines the optimization problem NSGA-II solves. For every architecture in a generation it
decodes the genotype into a layer list, trains the network for a fixed number of epochs and
returns two objectives to minimize: validation error (%) and MACs (millions). Architectures
that fail to build or train get a very bad fitness instead of stopping the search.
"""

import numpy as np
import torch
from pymoo.core.problem import Problem
from Evolution.TrainCnn_nW import CNNTrainW
from torchprofile import profile_macs
from pathos.pools import ProcessPool as Pool


class NNevalW(Problem):
    """
    Custom evaluation problem for neural networks using CGP-NAS.

    Attributes:
        nvar_real (int): Number of real-valued variables.
        epochNum (int): Number of epochs for training.
        dataimageset (str): Dataset name for training and validation.
    """

    def __init__(self, nvar_real=0, epochNum=1, dataimageset=None,size=80, validation=True, verbose=True,image_size=32,batch_size=128):
        """
        Initialize the evaluation problem.

        Args:
            nvar_real (int): Number of real-valued variables (default: 0).
            epochNum (int): Number of training epochs (default: 1).
            dataimageset (str): Dataset name for training and validation.
            size(int): Number of training dataset size % (default: 80) !!!
        """

        # n_var=1: pymoo sees each architecture as ONE variable (a CellCgpW object);
        # n_obj=2: error and MACs, both minimized.
        super().__init__(n_var=1, n_obj=2, n_constr=0, requires_kwargs=True)
        # Attributes
        self.validation = validation
        self.verbose = verbose
        self.imgSize = image_size
        self.batchsize = batch_size
        self.datasetname = dataimageset
        self.epochNum = epochNum  # [STRATEGY A] epochs of training per architecture
        self.size=size  # [STRATEGY B] percent of the training images used (CIFAR-100 only, see BaseDataset)
        # Bounds for real-valued variables, used by crossover and mutation (one block = 205 genes)
        self.xl = np.zeros(nvar_real)
        self.xu = 0.999999 * np.ones(nvar_real)




    @staticmethod
    def count_parameters(model):
        """
        Count the number of trainable parameters in a model.

        Args:
            model (torch.nn.Module): PyTorch model.

        Returns:
            int: Number of trainable parameters.
        """
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def eval_single_solution(self, individual, gpu_id):
        """
        Evaluate a single solution on a specific GPU.

        Args:
            individual: Individual neural network configuration.
            gpu_id (int): GPU ID for computation.

        Returns:
            list: Evaluation metrics [error, MACs, parameters].
        """

        # Fitness kept if anything fails: 100 % error and huge MACs, so the architecture
        # is dominated by any working one and NSGA-II discards it.
        error, macs, parameters = 100, 99999999999, 99999999999
        try:
            # Initialize training.
            # individual[0] is the CellCgpW; active_net_list() decodes it ([PIPELINE STEP 7]).
            # CNNTrainW builds the PyTorch net ([PIPELINE STEP 8]) and the data loaders.
            trainer = CNNTrainW(
                individual[0].active_net_list(),
                self.datasetname,
                validation=True,
                verbose=self.verbose,
                img_size=self.imgSize,
                batch_size=self.batchsize,
                size=self.size
            )
            # [PIPELINE STEP 9] Train from scratch for epochNum epochs; returns validation accuracy.
            # [STRATEGY C] Each call trains a NEW network from random weights and returns only the
            # final model, so a progressive budget needs a way to resume training (see CNNTrainW).
            evaluation, model = trainer(gpu_id, self.epochNum)
            error = (1 - float(evaluation)) * 100  # objective 1: validation error in %

            # Calculate MACs and parameters
            device = torch.device(f"mps" if torch.backends.mps.is_available() else f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu")
            input_tensor = torch.zeros(1, 3, self.imgSize, self.imgSize, dtype=torch.float, device=device, requires_grad=False)
            macs = profile_macs(model, input_tensor) / 1e6  # Convert to millions (objective 2)
            parameters = self.count_parameters(model) / 1e6  # Convert to millions (printed, not optimized)
        except Exception as e:
            print(f"Error during evaluation: {e}")

        print(f"GPU {gpu_id}: Metrics - [Error: {error}, MACs: {macs}, Parameters: {parameters}]")
        return [error, macs]



    def _evaluate(self, x, out, *args, **kwargs):
        """
        Evaluate the population of solutions.

        Args:
            x: Population of solutions.
            out: Dictionary to store the output metrics.
        """
        # [PIPELINE STEP 6] Evaluation. pymoo calls this once per generation with the new
        # individuals only (the initial population in generation 1, the children afterwards);
        # survivors keep the fitness they already have.
        # x has shape (n_individuals, 1); x[i] is a 1-element array holding a CellCgpW.
        # [STRATEGY C] This is where the whole batch of a generation is known, so successive
        # halving goes here: train all for E1 epochs, keep training only the best ones to E2
        # and E3, and write to out["F"] the error of the last stage each one reached.
        gpu_list = list(range(1))  # Adjust based on available GPUs
        index = 0  # position of the next individual to evaluate
        all_solutions = []  # [error, MACs] of every individual, in order

        for batch_idx in range(len(x) // len(gpu_list)):
            tasks = [(x[index + j], gpu_list[j]) for j in range(len(gpu_list))]  # one individual per GPU
            index += len(gpu_list)

            # Parallel evaluation using process pool (with one GPU, one individual at a time)
            with Pool(nodes=len(gpu_list)) as pool:
                batch_results = pool.map(lambda args: self.eval_single_solution(*args), tasks)
                all_solutions.extend(batch_results)

        # Store results: the objective matrix NSGA-II uses for survival and selection
        out["F"] = np.array(all_solutions, dtype=float)
        print("Final Evaluation Results:", out["F"])



