from tap import Tap

class Args(Tap):
    seed: int = 0
    output_dir: str = "result"
    """The directory to save the results to"""
    lr: float = 1.002E-0   # Initial learning rate
    device = 1
    
    lr_step_size: int = 5  # LR decays every lr_step_size epochs
    num_epochs: int = 150  # Number of epochs to train for
    eval_interval: int = 10
    t_window: int = 2

    """Evaluate every eval_interval epochs, and save checkpoint."""
    log_interval: int = 50  # Log training progress every log_interval batches
    measure_time: bool = False

    loss_name: str = "nmse"
    """
    The loss function to use for training.
    Choices: ['mse', 'nmse', 'mae', 'nmae'].
    """

    mode: str = "train"
    """"train" or "test" for train/test only"""

    model: str = "MSTransformer"
    # model: str = "TransMesh2D"
    # model: str = "lno"

    # batch_size: int = 16
    batch_size: int = 1
    eval_batch_size: int = 1

    # # Dataset hyperparamters
    # data_name: str = "dam_prop_geo_bc"
    # # data_name: str = "cylinderTWIN_prop"
    # # data_name: str = "cylinder_prop_geo_bc"
    # # data_name: str = "dam_prop"
    # # data_name: str = "cavity_prop_geo_bc"
    # # data_name: str = "tube_prop_geo_bc"
    # """Whether to normalize the boundary conditions."""
    # num_rows = 64
    # """Number ofrows in the lattice that represents the field."""
    # num_cols = 64
    # in_chan: int = 2
    # """Number of input channels, only applicable to autoregressive models"""
    # out_chan: int = 2
    # """Number of output channels, only applicable to autoregressive models"""
    
    # data_name: str = "houdini_fire"
    
    data_name: str = "shock_gaga"
    """Whether to normalize the boundary conditions."""
    num_rows = 128
    """Number ofrows in the lattice that represents the field."""
    num_cols = 128
    in_chan: int = 4
    """Number of input channels, only applicable to autoregressive models"""
    out_chan: int = 4
    """Number of output channels, only applicable to autoregressive models"""
    
    
    # data_name: str = "DiffusionReaction_2d"
    # data_name: str = "NSIncom_2d"
    # data_name: str = "CFD2D_2d"
    # data_name: str = "DoubleMachReflec_2d"
    # data_name: str = "DoubleMachReflec_2dsmall"

    """
    One of: 'laminar_*', 'cavity_*', 'karman_*', where * is used to
    indicate the subset to use. E.g., 'laminar_prop_geo' trains
    on the subset of laminar task with varying geometry and physical
    properties.
    """
    data_dir: str = "../data"
    """The directory that contains the CFDBench."""
    norm_props: int = 1
    """Whether to normalize the physical properties."""
    norm_bc: int = 1
    """Number of columns in the lattice that represents the field."""
    delta_time: float = 0.1
    """The time step size."""

    # MSTransformer hyperparameters
    mst_nhead: int = 4
    mst_num_layers: int = 6
    mst_d_model: int = 256
    mst_dim_feedforward: int = 1024
    segment_k: int = 2
    # mst_nhead: int = 8
    # mst_num_layers: int = 12
    # mst_d_model: int = 1024
    # mst_dim_feedforward: int = 4096
    # segment_k: int = 4

def is_args_valid(args: Args):
    assert any(
        key in args.data_name for key in ["poiseuille", "cavity", "karman"]
    )
    assert args.batch_size > 0
    assert args.model in ["MSTransformer", "TransMesh2D", "lno"]
