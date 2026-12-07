"""
Defines the hyperparameters of one CGP block: grid size (rows x cols), function set and
arities, and the kernel sizes and channel counts a node can choose from. It also derives
the constants the genotype code relies on, such as the number of nodes, the number of
inputs per node and the function id reserved for the block's output node.
"""
import numpy as np
from typing import List, Optional


class CartesianGPConfigurationW:
    """
    Configuration for Cartesian Genetic Programming (CGP) used in defining the structure
    of a genetic programming network. This class sets parameters for node arrangement,
    function types, channels, and kernel sizes.
    """

    def __init__(self,
                 rows: int = 0,
                 cols: int = 0,
                 level_back: int = 0,
                 min_active_num: int = 1,
                 max_active_num: int = 0,
                 funcs: Optional[List[str]] = None,
                 funAry: Optional[List[int]] = None,
                 channels: Optional[List[int]] = None,
                 kernels: Optional[List[int]] = None):
        """
        Initializes the configuration for a Cartesian Genetic Programming network.

        Args:
            rows (int): Number of rows in the CGP grid.
            cols (int): Number of columns in the CGP grid.
            level_back (int): Level of backward connections allowed.
            min_active_num (int): Minimum number of active nodes.
            max_active_num (int): Maximum number of active nodes.
            funcs (List[str], optional): List of function types for nodes.
            funAry (List[int], optional): List of function arities corresponding to each function.
            channels (List[int], optional): List of channels used for layers.
            kernels (List[int], optional): List of kernel sizes.
        """
        self.input_num = 1  # one block input: the image, or the previous block's output
        self.func_type = funcs if funcs is not None else []  # function names a node can take
        self.func_in_num = funAry if funAry is not None else []  # inputs used by each function

        # Initialize kernels and channels with defaults if not provided
        self.kernels = self._initialize_kernels(kernels)  # kernel sizes a node can use ([3, 5])
        self.channels = self._initialize_channels(channels)  # output channels a node can use

        # Set up output configuration
        self.out_num = 1  # one output node per block (decoded as Max_Pool or G_Avg_pool)
        self.out_type = ['full']  # placeholder name of the output node
        self.out_in_num = 1  # the output node has a single input

        # Set CGP grid properties
        self.rows = rows
        self.cols = cols
        self.node_num = self.rows * self.cols  # function nodes in the grid (10 x 4 = 40)
        self.level_back = level_back  # how many columns back a node may connect (only used when sampling)
        self.min_active_num = min_active_num  # unused by the code
        self.max_active_num = max_active_num  # unused by the code

        # Function type and arity settings
        self.func_type_num = len(self.func_type)  # number of functions (11)
        self.out_type_id = self.func_type_num  # function id reserved for the output node (11)
        self.out_type_num = len(self.out_type)

        # Determine the maximum number of inputs per function or output node.
        # It is the number of connection genes in every row of the genotype (2).
        self.max_in_num = max(
            max(self.func_in_num, default=0),
            self.out_in_num
        )

        # Validate configurations
        self._validate_configuration()

    def _initialize_kernels(self, kernels: Optional[List[int]]) -> List[int]:
        """Initializes kernel sizes with default values if not provided."""
        return kernels if kernels is not None else [3, 5]

    def _initialize_channels(self, channels: Optional[List[int]]) -> List[int]:
        """Initializes channel sizes with default values if not provided."""
        return channels if channels is not None else [32, 64, 96, 128]

    def _validate_configuration(self) -> None:
        """Validates the configuration parameters to ensure correct setup."""
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Rows and columns must be positive integers.")

        if not self.func_type:
            raise ValueError("Function types (funcs) cannot be empty.")

        if len(self.func_type) != len(self.func_in_num):
            raise ValueError("funcs and funAry must have the same length.")

        if any(ch <= 0 for ch in self.channels):
            raise ValueError("All channel values must be positive.")

        if any(k <= 0 for k in self.kernels):
            raise ValueError("All kernel sizes must be positive.")

    def __repr__(self) -> str:
        """Provides a string representation of the configuration."""
        return (
            f"CartesianGPConfigurationW(rows={self.rows}, cols={self.cols}, level_back={self.level_back}, "
            f"min_active_num={self.min_active_num}, max_active_num={self.max_active_num}, "
            f"func_type={self.func_type}, func_in_num={self.func_in_num}, "
            f"channels={self.channels}, kernels={self.kernels})"
        )
