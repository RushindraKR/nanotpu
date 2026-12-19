from dataclasses import dataclass


@dataclass(frozen=True)
class TPUConfig:
    """Hardware parameters - must match the tpu_top Verilog parameters."""
    N: int = 8          # systolic array is N x N
    IMEM_AW: int = 9
    UB_AW: int = 10
    WB_AW: int = 10
    ACC_AW: int = 10

    @property
    def ub_depth(self): return 1 << self.UB_AW

    @property
    def wb_depth(self): return 1 << self.WB_AW

    @property
    def acc_depth(self): return 1 << self.ACC_AW

    @property
    def imem_depth(self): return 1 << self.IMEM_AW

    def vparams(self):
        """iverilog -P overrides for the testbench top."""
        return {k: getattr(self, k) for k in ("N", "IMEM_AW", "UB_AW", "WB_AW", "ACC_AW")}
