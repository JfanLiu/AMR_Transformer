from typing import Tuple

from models.base_model import AutoCfdModel
from models.MSTransformer import MSTransformer
from models.Transolver_Structured_Mesh_2D import Model as Trans_Mesh_2D
from models.lno import LNO

from models.loss import loss_name_to_fn
from args import Args

def get_input_shapes(args: Args) -> Tuple[int, int, int]:
    """
    Returns the number of rows, columns, and case parameters depending on the
    `data_name`, `num_rows` and `num_cols` attributes of `args`.
    """
    if any(x in args.data_name for x in ["tube", "dam", "cylinder", "shock", "houdini", "DiffusionReaction", 'NSIncom_2d', 'DoubleMachReflec']):
        n_rows = args.num_rows + 2  # Top and bottom boundaries
        n_cols = args.num_cols + 1  # Left boundary
    else:
        assert "cavity" in args.data_name
        n_rows = args.num_rows
        n_cols = args.num_cols
    if "cylinder" in args.data_name:
        # vel_in, density, viscosity, height, width, radius, center_x, center_y
        n_case_params = 8
    elif "shock" in args.data_name:
        n_case_params = 0
    elif "houdini" in args.data_name:
        n_case_params = 0
    elif "DiffusionReaction" in args.data_name:
        n_case_params = 0
    elif "CFD2D" in args.data_name:
        n_case_params = 0
    elif "NSIncom" in args.data_name:
        n_case_params = 0
    elif "DoubleMachReflec" in args.data_name:
        n_case_params = 0    
    else:
        assert any(x in args.data_name for x in ["cavity", "tube", "dam"])
        # vel_in, density, viscosity, height, width
        n_case_params = 5  # physical properties
    return n_rows, n_cols, n_case_params


def init_model(args: Args) -> AutoCfdModel:
    """
    All instances of autoregressive models goes through this.
    """
    loss_fn = loss_name_to_fn(args.loss_name)
    n_rows, n_cols, n_case_params = get_input_shapes(args)

    if args.model == "MSTransformer":
        model = MSTransformer(
            in_chan=args.in_chan,
            out_chan=args.out_chan,
            n_case_params=n_case_params,
            loss_fn=loss_fn,
            nhead=args.mst_nhead,
            num_layers=args.mst_num_layers,
            d_model=args.mst_d_model,
            dim_feedforward=args.mst_dim_feedforward,
            k=args.segment_k,
        ).cuda()
        return model
    elif args.model == "TransMesh2D":
        model = Trans_Mesh_2D(
            loss_fn=loss_fn,
            space_dim=2,
            n_layers=3,
            n_hidden=256,
            dropout=0.0,
            n_head=8,
            Time_Input=False,
            mlp_ratio=1,
            fun_dim=0,
            out_dim=2,
            slice_num=64,
            ref=8,
            unified_pos=0,
            H=args.num_cols, W=args.num_rows).cuda()
        return model
    elif args.model == "lno":
        model_attr = dict(time=None)
        branch_dim = (n_cols-1) * (n_rows-2)
        x_dim = 2
        y1_dim = 2
        model = LNO(
            4, 512, 256, 8, 3, 
                    x_dim, y1_dim, y1_dim, "Attention_Vanilla", "GELU", model_attr,
            loss_fn=loss_fn,
            ).cuda()
        return model
    else:
        raise ValueError(f"Invalid model name: {args.model}")
