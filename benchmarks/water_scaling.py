"""Construct factors on the deterministic water lattice. The default runs one water."""

from pyscf import gto
from threadpoolctl import threadpool_limits

from gthc._core import runtime

from . import common
from .geometries import model_occupied, water_cluster


def main():
    cli = common.parser(__doc__)
    cli.add_argument("--waters", nargs="+", type=int, default=[1])
    cli.add_argument("--basis", default="cc-pvqz")
    args = common.configure(cli)
    rows = []
    with threadpool_limits(limits=args.threads, user_api="blas"):
        for count in dict.fromkeys(args.waters):
            mol = gto.M(atom=water_cluster(count), basis=args.basis, unit="Angstrom", verbose=0)
            fit, out, row = common.construct(f"water_{count:03d}", mol, args, "scaling")
            row["waters"] = count
            if args.benchmark_jk:
                occupied, row["occupied_residual"] = model_occupied(mol)
                gpu = runtime.open_gpu(args.execution, runtime.RESOURCE_POLICY)
                row.update(common.benchmark_jk(fit, occupied, out, args, gpu))
            rows.append(row)
            common.summary(args.output, "water_scaling", rows)


if __name__ == "__main__":
    main()
