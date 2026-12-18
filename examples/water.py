"""One small calculation, no SCF, saved factors or benchmark suite required."""

from gthc import build_thc

factors = build_thc(
    atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
    basis="cc-pvdz",
)
X, Y = factors.X, factors.Y
print("X", X.shape, "Y", Y.shape)
print("Corrected (00|00)", factors.eri(0, 0, 0, 0), "Ha")

# Z is optional. Only request this dense matrix when R × R fits in memory.
Z = factors.Z
print("Z", Z.shape)
