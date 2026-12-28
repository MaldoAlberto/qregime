# SwapStrategy vs SabreSwap (routing)

Code: `swapstrategy_density_sweep.py`. Compares the real SWAP count by density of
the interaction graph.

**Result**: SwapStrategy is constant (~120 SWAPs) over the whole sweep (density
0.15-1.00); SabreSwap goes from 18 to 274 SWAPs and then DROPS to 132 at
density=1.0 -- a real anomaly, reproduced in two independent runs with different
graphs, and still unexplained.

**Two real counting bugs, already fixed**: forced basis_gates and
decompose(reps>=1) synthesized SWAP->3xCX before counting, separately hiding the
real SWAP count of both methods.
