# EC991 Week 5: comparative statics (lecture slides 73 to 77):
# the baseline, a higher entry cost (c_e = 60) and a higher fixed cost (c_f = 30).
# Then the exit rate as c_e rises, with the exit rule on the grid and with the lottery.
# Run from the package folder:  python run/comparative_statics.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ec991week5 import *

cases = {"baseline": Industry(), "c_e = 60": Industry(c_e=60.0), "c_f = 30": Industry(c_f=30.0)}
stats = [industry_stats(solve_equilibrium(ind)) for ind in cases.values()]
print(" " * 23 + "".join(f"{name:>12}" for name in cases))
for name, key, digits in [("price p", "p", 4), ("exit threshold", "z_tilde", 4),
                          ("entry = exit rate", "entry_rate", 4), ("mean age", "mean_age", 2),
                          ("number of firms", "firms", 4), ("average size", "avg_size", 2),
                          ("output Y", "Y", 3), ("aggregate profits", "profits", 3)]:
    print(f"  {name:21}" + "".join(f"{getattr(st, key):12.{digits}f}" for st in stats))


def exit_rate(ind, **kwargs):
    return industry_stats(solve_equilibrium(ind, **kwargs)).entry_rate


print("\nExit rate as c_e rises: the exit rule on the grid jumps; the lottery does not")
print("   c_e    grid, n_z = 101   lottery, n_z = 101   grid, n_z = 1001")
for c_e in range(36, 49, 2):
    print(f"  {c_e:4d}   {exit_rate(Industry(c_e=c_e)):15.4f}   {exit_rate(Industry(c_e=c_e), exit='lottery'):18.4f}"
          f"   {exit_rate(Industry(c_e=c_e, n_z=1001)):16.4f}")
