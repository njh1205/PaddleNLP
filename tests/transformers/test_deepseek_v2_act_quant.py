# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

pytest.importorskip("triton")
torch = pytest.importorskip("torch")

from paddlenlp.transformers.deepseek_v2.kernel import act_quant_kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_act_quant_all_zero_block_has_no_nan():
    """An all-zero block has scale 0; dividing by it must not produce NaNs."""
    x = torch.zeros((2, 128), device="cuda", dtype=torch.bfloat16)
    x[1] = 1.0
    # float16 output works on every CUDA arch and reproduces the same 0/0 NaN;
    # the guard is dtype-independent.
    y = torch.empty_like(x, dtype=torch.float16)
    s = torch.empty((2, 1), device="cuda", dtype=torch.float32)
    act_quant_kernel[(2,)](x, y, s, BLOCK_SIZE=128)
    torch.cuda.synchronize()

    assert torch.isnan(y[0].float()).sum().item() == 0
    assert torch.isnan(y[1].float()).sum().item() == 0
    assert s[0].item() == 0.0
