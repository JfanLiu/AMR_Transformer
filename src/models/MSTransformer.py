from typing import Optional

import torch
from torch import nn, Tensor
import math

from .base_model import AutoCfdModel
from normalization import Normalizer

class SinusoidalPositionalEncoding3D(nn.Module):
    def __init__(self, d_model):
        super(SinusoidalPositionalEncoding3D, self).__init__()
        self.d_model = d_model

        # 动态分配给 x, y, depth 的编码维度
        self.d_model_x = d_model // 3
        self.d_model_y = d_model // 3
        self.d_model_depth = d_model - self.d_model_x - self.d_model_y  # 剩下的给 depth

    def create_position_encoding(self, pos, d_model):
        pe = torch.zeros(pos.size(0), d_model).to(pos.device)  # (b*n, d_model)

        # 生成 div_term，直接与 d_model 对应
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)).to(pos.device)

        pe[:, 0::2] = torch.sin(pos.unsqueeze(1) * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(pos.unsqueeze(1) * div_term)
        else:
            pe[:, 1:d_model:2] = torch.cos(pos.unsqueeze(1) * div_term[:-1])

        return pe

    def forward(self, x, y, depth):
        # x, y, depth 的形状均为 (b, n)，表示的是实际坐标
        batch_size, n = x.size()

        # 展平 (b, n) 为 (b*n) 以计算位置编码
        x_flat = x.view(-1)  # (b*n,)
        y_flat = y.view(-1)  # (b*n,)
        depth_flat = depth.view(-1)  # (b*n,)

        # 分别对 x, y 和 depth 计算位置编码
        pe_x = self.create_position_encoding(x_flat, self.d_model_x)  # (b*n, d_model_x)
        pe_y = self.create_position_encoding(y_flat, self.d_model_y)  # (b*n, d_model_y)
        pe_depth = self.create_position_encoding(depth_flat, self.d_model_depth)  # (b*n, d_model_depth)

        # 拼接 x, y, depth 的位置编码
        pos_encoding = torch.cat([pe_x, pe_y, pe_depth], dim=1)  # (b*n, d_model)

        # 重新恢复为原始形状 (b, n, d_model)
        pos_encoding = pos_encoding.view(batch_size, n, self.d_model)

        return pos_encoding
    
global_regions_for_empty = None

class MSTransformer(AutoCfdModel):
    def __init__(
            self,
            in_chan: int,
            out_chan: int,
            n_case_params: int,
            loss_fn: nn.Module,
            nhead: int,
            num_layers: int,
            d_model: int = 64,
            dim_feedforward: int = 256,
            k: int = 2,
    ):
        super().__init__(loss_fn)
        # assert in_chan == out_chan
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.n_case_params = n_case_params
        self.nhead = nhead
        self.num_layers = num_layers
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward

        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=0.0, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        # self.linear1 = nn.Linear(in_chan*k*k + n_case_params, d_model)  # dim * k * k + ncp
        self.linear1 = nn.Linear(in_chan * k * k + n_case_params, d_model)  # dim * k * k + ncp
        self.linear2 = nn.Linear(d_model, out_chan * k * k)
        # self.LN_input = nn.LayerNorm(d_model)

        self.positional_encoding_3d = SinusoidalPositionalEncoding3D(d_model)

        self.k = k
        self._output_normalizer = Normalizer(size=out_chan, name='output_normalizer', device='cuda')
        self._node_normalizer = Normalizer(size=in_chan, name='node_normalizer', device='cuda')

    def forward(
            self,
            inputs: Tensor,
            case_params: Tensor,
            mask: Optional[Tensor] = None,
            label: Optional[Tensor] = None,
            inputs_copy: Optional[Tensor] = None,
        valid_mask: Optional[Tensor] = None,  # 添加 valid_mask 参数
        **kwargs,
    ) -> dict:
        """
        Args:
        - inputs shape: (B, N, k, k, dim)
        - case_params: (B, 3)
        - mask: (h, w) or (B, h, w). 1 for interior, 0 for boundaries.
        - label: (B, out_chan, h, w)
        - valid_mask: (B, N) 表示每个 patch 是否有效

        Returns:
            (B, out_chan, h, w) or (B, out_chan, h, w), loss
        """

        # inputs shape: (B, N, k, k, dim)

        max_size_para = case_params[:, -1]
        case_params = case_params[:, :-1]
        # temp_inputs = inputs.clone()
        # mask = mask.unsqueeze(1)  # (B, 1, h, w)

        # 提取位置信息并编码
        depth = inputs[:, :, :, :, -3].mean(dim=(2, 3))  # shape: (B, N)
        x = inputs[:, :, :, :, -2].mean(dim=(2, 3))  # shape: (B, N)
        y = inputs[:, :, :, :, -1].mean(dim=(2, 3))  # shape: (B, N)
        x = x / max_size_para.unsqueeze(1)  # shape: (B, N)
        y = y / max_size_para.unsqueeze(1)  # shape: (B, N)
        pos_encoded = self.positional_encoding_3d(x, y, depth)  # shape: (B, N, d_model)

        # 去掉绝对的xy
        inputs = inputs[:, :, :, :, :-3]  # (B, N, k, k, dim-3)

        B, N, k, _, dim = inputs.shape

        residual = inputs[:, :, :, :, :self.out_chan]  # assume first out_chan elements are output attributes
        inputs = self._node_normalizer(inputs.reshape(B * N * k * k, -1))

        # residual = residual.reshape(B*N, -1)  # (B, N, out_c*k*k)
        inputs = inputs.reshape(B, N, dim * k * k)  # shape: (B, N, dim*k*k)

        # Add case params as additional channels
        case_params = case_params.unsqueeze(1).expand(-1, N, -1)  # (B, N, c)

        inputs_combined = torch.cat(
            [inputs, case_params], dim=2
        )  # (B, N, dim*k*k+c)

        inputs_combined = self.linear1(inputs_combined)
        # inputs_combined = self.LN_input(inputs_combined)
        inputs_combined += pos_encoded

        inputs_transformed = self.transformer(inputs_combined)  # (B, N, d_model)
        inputs_final = self.linear2(inputs_transformed)  # (B, N, out_c*k*k)

        preds = inputs_final
        # preds = self._output_normalizer.inverse(preds.reshape(B * N * k * k, -1))
        preds = preds.reshape(B, N, k, k, dim)

        if label is not None:
            label = label-residual
            label_normal = self._output_normalizer(label.reshape(-1, self.out_chan))
            label_normal = label_normal.reshape(B, N, k, k, self.out_chan)
            loss = self.loss_fn(preds=preds, labels=label_normal)
            return dict(
                preds=preds,
                loss=loss,
            )
        else:
            return dict(preds=preds)

    def generate(
            self,
            inputs: Tensor,
            case_params: Tensor,
            mask: Optional[Tensor] = None,
    ):
        outputs = self.forward(inputs, case_params=case_params, mask=mask)
        preds = outputs["preds"]
        return preds