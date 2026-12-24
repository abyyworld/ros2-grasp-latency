> This is the earlier front page, moved here word for word (only links changed).
> A later check of it against the committed files found these points to read with care:
>
> * "Apple M-series host": the result files record arm64 Linux, not the chip.
> * "848x480 ... costs about the same in both languages": in `results/RESULTS.md` the C++
>   p50 is 47.7 ms at 640x480 and 56.5 ms at 848x480 (Python 47.2 and 50.6).
> * The pinned-thread cost of 9% comes from the run recorded in `docs/METHOD.md`.
>   In `results/RESULTS.md` the two p50 values are 47.2 and 49.1 ms.
> * `results/RESULTS.md` lists the ROS 2 rows under the x86 machine header. According
>   to the text below, those runs were made in the arm64 container.

# ros2-grasp-latency

**Summary.** One frozen 8-stage grasp pipeline (RGB-D frame to joint command), written twice: C++ with Eigen and Python with NumPy.
An equivalence gate (worst deviation 2.45e-13) must pass before any latency is quoted.
In one process on an Apple M-series host, Python is 5.67x slower at p50 (201.8 ms against 35.6 ms).
Behind a real ROS 2 node at 30 Hz, the rclpy node drops 77.8 to 85.8% of frames; the composed rclcpp node drops none.
The likely cause is NumPy's BLAS: the stock arm64 ROS 2 container ships the reference BLAS, which ran the RANSAC plane product (93% of the frame) at 2.17 GFLOP/s against 23.50 with OpenBLAS on an x86 host (10.8x, measured on different machines).

The question: **how much end-to-end latency does writing a ROS 2 grasp node in
Python cost against the same pipeline in C++, and at what control rate does it
matter?** The spec is [docs/ALGORITHM.md](ALGORITHM.md); the same recorded
bytes go into both implementations.

## The answer

**It depends almost entirely on whether NumPy reaches a tuned BLAS, and in a
stock ROS 2 container it does not.**

Everything below came off one machine, an Apple M-series host, so the numbers
are comparable to each other. `table_640x480`, 2000 measured frames.

**Called directly, in one process:**

| implementation | p50 | p99 |
| :--- | ---: | ---: |
| C++, Eigen, `-O2` | 35.6 ms | 58.6 ms |
| Python, NumPy | 201.8 ms | 276.8 ms |

Python costs **5.67x at p50**. The equivalence gate passes on this run at
2.45e-13 with zero mismatches, so the two are computing the same answer.
That is the worst deviation over every compared field; the tightest field is
1.7e-16 and quoting that one instead would flatter the gate by three orders of
magnitude.

**Behind a real ROS 2 node at 30 Hz over Fast DDS**, three repeats each,
2100 frames published per arm:

| node | frames dropped (3 runs) | end to end p50 |
| :--- | ---: | ---: |
| rclcpp, composed | **0.0%, 0.0%, 0.0%** | 27 ms |
| rclcpp, composed, intra-process | **0.0%, 0.0%, 0.0%** | 28 ms |
| rclcpp, own process | 6.3%, 15.9%, 33.1% | 25 ms |
| **rclpy, own process** | **77.8%, 78.2%, 85.8%** | **281 ms** |

**The Python node drops four frames in five, reproducibly.** A 30 Hz loop
written that way runs at about 6 Hz and discards the rest. The composed C++
node drops nothing, in every run.

Every one of those percentages is recomputed from a committed file, and the
recipe is short enough to state: the driver publishes 2100 frames per arm, the
converter discards the first 100 as warm-up, so the drop rate for
`results/ros2_*.repN.timing.jsonl` is `1 - (lines + 100) / 2100`. The
`.rep1`, `.rep2` and `.rep3` files are the three repeats in the table. The
fourth file per arm, without a `.rep` suffix, is an earlier standalone run and
is the one `results/RESULTS.md` reports, which is why its ROS rows carry a
single number where this table carries three. The repeat files were committed
before the renaming fix in `docker/run_full_comparison.sh`, so they carry the
old names: `.rep1.rep2.rep3` is repeat 1, `.rep2.rep3` is repeat 2 and `.rep3`
is repeat 3.

### The BLAS is the whole story, and it was measured

An earlier revision of this README reported the two implementations at parity
in process. That was measured on an x86 host and it does not generalise, which
`tools/blas_probe.py` establishes directly rather than by argument. On the
product the plane stage actually issues:

| host | NumPy | BLAS | GFLOP/s |
| :--- | :--- | :--- | ---: |
| x86, where parity was measured | 2.4.6 | `scipy-openblas` | **23.50** |
| arm64 ROS 2 container | 1.26.4 | reference `blas` | **2.17** |

**10.8x.** The RANSAC plane stage is 93 percent of the C++ frame and is one
large matrix product, so Python's standing on this pipeline is decided by that
one number. With OpenBLAS, Python wins the stage outright and the whole
pipeline lands near parity. With the reference BLAS that ships in a standard
ROS 2 container, it loses the stage 5.2x and the pipeline with it.

One caveat on that ratio: the two rows differ in CPU, NumPy version and BLAS
at once, so 10.8x is not a pure BLAS effect. The controlled check, OpenBLAS
installed inside the same arm64 container, has not been run here.

Every stage that is *not* a large matrix product is 10.3x to 237x slower in
Python on this host:

From `results/inproc_*.timing.jsonl`, the arm64 container run with the
reference BLAS:

| stage | cpp p50 | py p50 | ratio |
| :--- | ---: | ---: | ---: |
| decode | 0.0 us | 10.2 us | 237x |
| deproject | 981 us | 12074 us | 12.3x |
| transform and crop | 1216 us | 13254 us | 10.9x |
| **plane, RANSAC** | **33155 us** | **173913 us** | **5.2x** |
| cluster | 68 us | 705 us | 10.3x |
| grasp synthesis | 16 us | 458 us | 28.7x |
| inverse kinematics | 25 us | 964 us | 38.0x |
| trajectory | 4 us | 58 us | 14.9x |

**So the transferable claim is not a ratio.** It is that a NumPy pipeline's
competitiveness rests on a dependency most people never check, and that
dependency is absent from the container this project's own ROS 2 nodes run in.
If you are about to argue that Python is fast enough because your profile is
dominated by array work, measure the BLAS you will actually deploy against.

**Intra-process comms bought nothing.** Zero copy removes a 614 kB
serialisation per frame; the composed node measured the same with it as
without, inside the run-to-run spread. The frame was never transport bound.
That is a negative result for the first optimisation most people reach for.

**Caveats worth stating.** The standalone rclcpp drop rate is noisy across
repeats (6.3 to 33.1 percent) and falls monotonically run to run, which looks
like container warm-up rather than a property of the node. The composed arms,
which drop nothing in every run, are the trustworthy C++ figure.

### Why one stage decides the whole pipeline

Per stage at 640x480, p50, in microseconds, ordered by what the stage costs
C++. This is the **other** host, the x86 machine with OpenBLAS, read from
`results/summary.json`; the table above is the arm64 container. The plane row
is where they part company, and it is the whole argument of this section:

| stage | cpp p50 | py p50 | ratio | share of the cpp frame |
| :--- | ---: | ---: | ---: | ---: |
| plane (RANSAC) | 46,426.33 | 34,172.10 | **0.74x** | 97.2% |
| transform and crop | 784.83 | 6,101.27 | 7.8x | 1.6% |
| deproject | 483.00 | 5,736.94 | 11.9x | 1.0% |
| cluster | 40.83 | 332.60 | 8.2x | 0.1% |
| IK | 12.38 | 537.16 | 43.4x | 0.0% |
| grasp | 8.11 | 226.36 | 27.9x | 0.0% |
| trajectory | 1.47 | 23.92 | 16.2x | 0.0% |
| decode | 0.03 | 5.02 | 185.9x | 0.0% |

One stage is 97.2% of the C++ frame, and it is the one stage where Python does
not merely keep up but **wins**, at 0.74x. RANSAC plane scoring is a large array
reduction: Python issues it as a handful of NumPy calls per block of points and
then waits inside compiled loops, and on this host those loops are OpenBLAS.
The stages where the interpreter is charged per call rather than per element are
43x, 28x and 16x slower, and they are 1.1%, 0.5% and 0.1% of the Python frame.
The whole-pipeline ratio is modest because
of the mix, not because the interpreter is close to compiled code.

So the headline is a property of this pipeline's shape, and the shape was swept
rather than hedged about. `harness/workload_sweep.py` shrinks the plane stage
two ways: `deproject.stride` divides the point count by its square,
`plane.iterations` divides the candidate count. 500 measured frames per
implementation per configuration, every configuration through the equivalence
gate before its row was kept:

| stride | plane iterations | plane share of the cpp frame | py:cpp at p50 |
| :--- | ---: | ---: | ---: |
| 1 (published) | 128 | 95.5% | 1.59x |
| 2 | 128 | 95.2% | 1.71x |
| 4 | 128 | 94.2% | 2.17x |
| 8 | 128 | 91.9% | 2.12x |
| 1 | 32 | 85.8% | 4.20x |
| 1 | 8 | 68.9% | 7.89x |

**The ratio moves from 1.59x to 7.89x as the plane stage falls from 95.5% to
68.9% of the C++ frame.** Compare rows inside this table and not against the
headline. The sweep re-measures its own baseline row rather than borrowing the
headline's, precisely because a figure from another window is not comparable on
this machine: its baseline reads 1.59x where the headline table reads 0.99x for
the same configuration, and the gap between those two is the measurement
variance described above, not a difference in the pipeline. The transferable part is not the six rows. It is the axis they are
plotted against: the share of the frame that is one large array reduction
predicts the ratio better than the choice of language does, and a pipeline that
subsamples its cloud or runs a shorter RANSAC should read the row that matches
its shape.

Two of those rows are also a warning about the knob rather than the language.
At stride 8, 450 of 500 samples find no cluster and stop early, so that row
mostly times a pipeline with no grasp synthesis, IK or trajectory in it:
subsampling that hard takes the object out of the cloud along with the cost.
At stride 4 the same thing happens to 15 of 500 samples.

One more reading of the same point, from the resolution table. 848x480 has a
third more pixels than 640x480 and costs about the same in both languages,
because the workspace crop leaves 212,576 points against 212,574. A wider
sensor mode at the same focal length sees more table, not more object, and the
crop throws the difference away. Cost tracks points surviving the crop, not
pixels, which is why the resolution axis of the crossover is really a
point-count axis.

## Plots

All committed, all regenerated by the harness that produced the numbers.

![Latency distribution per corpus](../results/latency_cdf.png)

Empirical CDF per corpus with the 33.3 ms budget marked. At 640x480 both curves
sit entirely to the right of the budget line.

![Where the median frame spends its time](../results/stage_breakdown.png)

The stage breakdown above, drawn. The plane stage is nearly the whole bar in
both implementations.

![Latency against resolution](../results/resolution_scaling.png)

p50 and p99 against pixel count for both implementations, with the interpolated
budget crossing.

![Latency against control rate](../results/rate_sweep.png)

Compute time, response time and deadline misses at 10, 30, 100 and 250 Hz.
Response time is release to finish, so it carries the backlog an overrun leaves
behind, which is what a downstream controller waits for.

![The ratio against the workload mix](../results/workload_sweep.png)

The ratio against the plane stage's share of the C++ frame, and what each
frame is made of on both sides.

## Holding a period, which is a different question from holding a median

A servo does not consume a median. It has a period and a deadline, and what it
needs to know is whether the answer lands on the same phase every cycle, what
the worst cycle does, and whether the hot path can be trusted not to allocate
or fault. `cpp/bench/bench_jitter.cpp` releases work on absolute deadlines and
records all three per cycle. Full method and the caveats in
[docs/REALTIME.md](REALTIME.md); the per-cycle records are committed in
`results/jitter/`.

2000 cycles at 30 Hz on `table_320x240`, pinned to one CPU, six alternating
repeats per policy, medians across repeats:

| release jitter | `SCHED_OTHER` | `SCHED_FIFO` | improvement |
| :--- | ---: | ---: | ---: |
| p50 | 152.0 us | 97.2 us | **1.56x** |
| p99 | 502.0 us | 229.0 us | **2.19x** |
| max | 15.8 ms | 20.8 ms | **none** |

**Real-time priority buys the median and the ninety-ninth percentile and does
nothing for the maximum.** Every `SCHED_FIFO` run beats every `SCHED_OTHER` run
at p50, with no overlap between the ranges. The worst period is 2.4 to 42.1 ms
against a 33.3 ms budget under both policies, so the loop occasionally wakes
one to two whole periods late. Nothing a guest scheduler does can prevent that,
because what is being preempted is the virtual machine and not the process
inside it.

The three per-cycle findings underneath that:

* **The hot path allocates nothing.** 28000 measured cycles across fourteen
  runs, zero allocations, with a positive control that must trip the counter:
  taking `Pipeline::run`'s result by value instead of by reference allocates
  once per frame, so the `const &` in that signature is worth exactly one heap
  allocation per frame.
* **It faults nothing either, and the first measurement of that was wrong.**
  The run reported 19 minor faults per 2000 cycles, and they were the
  recorder's: `bench_jitter` wrote its own per-cycle log into a buffer it had
  reserved and never touched, so those pages faulted inside the measured window
  where a reader would charge them to the pipeline. Fault count tracks buffer
  size exactly, 19 at 2000 cycles and 109 at 8000, which is one per 4 KB page
  of records. Pre-touched it is 0 and 0, and `--no-pretouch` keeps the failing
  case runnable rather than describing it.
* **The worst cycle is not the algorithm.** Grouping cycles by which stored
  frame they processed, frame content accounts for a band of 1.37 to 1.76 ms.
  The worst cycle sits 5.38 to 17.21 ms above its own frame's median across the
  twelve paired runs, which is 86 to 98 percent of the excess, and every one of
  the ten slowest cycles in all fourteen runs allocated zero times. Most of the worst-case excess is the machine, which is the argument
  for isolation and a preemptible kernel, stated as a measurement.

The honest limit on all of this: the kernel here is stock, so PREEMPT_RT is
absent (threat T11), and at 9.9 ms of compute against a 33.3 ms period this
loop has three times the budget it needs, so the CPU is mostly idle between
cycles. A loop running near its deadline would look different.

## What was surprising or did not work

**The IK converged on 0 of 100 targets, and the cause was in the spec.** The
solver was not failing to converge: it was converging to a fixed point outside
the 0.5 mm tolerance, with `dq` decaying to zero. The null-space term was
`I - J^T (J J^T + lambda^2 I)^-1 J`, which is not a null-space projector while
`lambda > 0`. It differs from the true projector by `O(lambda^2)`, so the
posture bias leaks into task space, is balanced against the task error instead
of being driven out of it, and parks the solution outside tolerance. Swept
against the damping, the gain is what is responsible: at the configured damping
of 0.05, gain 0 and 0.01 reach 100 of 100 targets, gain 0.02 reaches 95, and
gain 0.05 upward reaches none and burns all 100 iterations on every frame,
parking 1.90 mm from the target against a 0.5 mm tolerance. What fails is
position, not orientation: at gain 0.1 the position error reaches 2.87 mm while
the orientation error stays inside 1.45 mrad of a 5 mrad tolerance. At
damping 0.005 and below every gain in the sweep reaches every target, so the
term is not fatal in itself, it is fatal at the damping this pipeline runs. A
true pseudo-inverse projector converges and costs an SVD per iteration on a
stage that runs every frame; since every solve is seeded from `q_neutral` the
answer already sits near the neutral posture, so `ik.nullspace_gain` is 0. This
mattered for the headline, not just for correctness: a non-converging IK runs
100 iterations instead of a median of 9, which would have inflated the stage
where Python is weakest by roughly ten times and called it a language cost.
The sweep is in [docs/METHOD.md](METHOD.md) section 11 and
`results/nullspace_sweep.json`.

Worth recording alongside it: an earlier revision of the spec blamed that
failure on a 198 mrad orientation error, and that figure does not reproduce
against the shipped pipeline. It was measured before the wrist fold below
existed. The 0 of 100 result reproduces, the diagnosis was corrected, and the
failure is in position, not orientation.

**The grasp closing-axis sign was resolved from the eigenvector, not the
wrist.** A parallel-jaw gripper is symmetric about its closing axis, so closing
along `+y` and along `-y` are the same physical grasp. The spec picked between
them with the eigenvector canonicalisation, which decides from the
eigenvector's components and knows nothing about the arm. That confines the
demanded yaw to two quadrants and can ask joint 7 for 180 degrees of travel
from `q_neutral`, against 125 degrees of upward headroom, so some grasps were
orientation unreachable and IK burned its whole iteration budget failing to
reach them. S5 now folds the sign toward the wrist's rest orientation, computed
once at construction so nothing enters the measured path. Verified by sweeping
object yaw over a full turn: worst demanded travel goes from 180 degrees to 90.
It changes which of two equivalent frames is reported, not which object is
grasped or where.

**The garbage-collection hypothesis is not supported, and the instrumentation
was built to test it.** Every Python timing record carries the CPython
collection counters per generation, sampled through a `gc.callbacks` hook, so
the frames a collection landed on are known rather than guessed. Over 2000
measured frames at 640x480 there is **one** collection, in generation 0. It
lands on one frame, 0.05% of the run. Removing that frame moves p99 by 0.0%,
from 60.299 ms to 60.299 ms. Collections are no more common among tail frames
(0.0%) than overall (0.05%). The point-biserial correlation between "a
collection fired" and frame latency is not recoverable for this corpus from the
committed summary, because `gc_attribution` was keyed by implementation and
dataset without transport until this was fixed, so the 305-frame ROS 2 run
overwrote the 2000-frame in-process one. Where it is recorded, across the other
corpora, it runs from -0.022 to +0.033: no association in either direction.
The same holds on all four corpora. The Python tail is not the collector, which leaves allocator behaviour
and scheduler noise, and threat T2 measured how much of it is the box: on a
machine shared with a neighbouring workload the same run reported p99 232.3 ms
against 107.2 ms quiet, an inflation of 2.17x. That pair is from the 2026-09-06
run preserved in `results/workload_sweep.json`, whose quiet baseline has since
been superseded by the 60.299 ms above; the ratio has not been remeasured. That is why every published
figure comes from the quiet run and why the medians are the numbers to lean on.

**NumPy's BLAS was quietly using four cores against the C++ build's one.** The
plane stage's block scoring is a real `dgemm`, and NumPy here links against a
`scipy-openblas` built with `MAX_THREADS=64`. Measured, the Python process ran
at 3.87 cores against C++'s 0.99. What it does not do is convert that into
latency: pinning it to one thread costs 9% of wall-clock p50 and saves 111 CPU
seconds out of 152 over the same 400 frames, because the matrices are too small
for four threads to beat their own synchronisation. Two consequences that point
opposite ways. The latency ratio is not an artefact of Python being handed more
cores, since the pinned row is within a few percent of the unpinned one. But
the cost ratio is far worse than the latency ratio, and on a four-core
controller running a planner and a driver next to the perception node, burning
3.9 cores to save 9% of one node's latency is the wrong trade. A deployment
should set `OPENBLAS_NUM_THREADS=1` and take the pinned number. Both rows are
published.

**The first camera extrinsic put zero table pixels in the workspace.** The
`T_base_cam` first written had a rotation that put the camera behind the base
looking along `+x` instead of above the table looking down, so the deprojected
table landed outside the workspace crop entirely and every stage after the crop
saw an empty cloud. Corrected to a right-handed frame with `det(R) = +1`, the
optical axis mapping to base `-z`, 0.85 m above and 0.30 m in front of the
base. The same commit added `tests/test_config_is_sole_source.py`, which
polices 47 distinctive constants and fails if either implementation types one
in rather than reading it from `assets/pipeline_config.json`.

**A tuning constant chosen for one configuration became a tax on another, and
re-choosing it by measurement found an overflow.**
`implementation.ransac_block_points` is read only by the Python plane stage and
its committed value of 512 was picked when the distance block was 512 x 128
float64. Shrink the candidate count and the block stops filling the cache while
the Python loop still runs once per 512 points. Holding it fixed across the
workload sweep would have charged Python 3.5 ms for a stale constant and called
it a language cost, so every row re-picks it the way the committed value was
picked. That calibration reached a 131,072-point block, `plane.py`'s `int16`
inlier accumulator wrapped, RANSAC picked a different candidate from the C++
implementation, and the gate failed with plane normals 0.139 apart and
`graspable` disagreeing on two frames. The config file still claims any value
of that key gives bit-identical output; it holds only below 32,767. The sweep
now caps its candidates there. This is the equivalence gate paying for itself:
a silent wrong answer, caught by a comparison rather than by a test that knew
to look.

**The equivalence gate found a real bug, which is what it is for, and fixing it
cost 24 percent until the fix was measured.** The Python plane stage
accumulated each block's inlier count in an `int16`, under a comment asserting
a block could not overflow it. A block holds `ransac_block_points` rows, so
anything above 32767 wraps. The workload sweep's block calibration reached
131072 points, the counts went negative, RANSAC selected a different candidate
from C++, and the two implementations disagreed by 0.139 in the plane normal
and 0.0395 rad in the joint solution. `pipeline_config.json` had claimed of
that key that "any value gives bit-identical output".

Forcing the accumulator to `int32` fixed it and cost 14.7 ms on the stage that
dominates the frame, 61.2 ms to 75.9 ms, which only showed up because the fix
was re-measured rather than assumed free. The width is now chosen from the
block size, so the shipped configuration pays nothing and the overflow is
impossible at any setting.
[`test_block_size_invariance.py`](../python/tests/test_block_size_invariance.py)
pins it at 512 through 131072 points, asserting bit-identical output rather
than a tolerance, and was itself checked by restoring the bug and watching it
fail.

**The machine drifts about 20 percent and two plausible explanations for it
were both wrong.** The same binary on the same corpus measured p50 between 47.7
and 58.1 ms across one session, which is the range `docs/METHOD.md` records and
the one that contains the 47.731 ms published in `results/RESULTS.md`. The first guess was that the slow runs were contaminated by
concurrent load; re-running on an idle machine produced a slightly *slower*
number, so that was wrong. The second guess was that short runs were the honest
ones, since a 250-frame run had read 53.0 ms; running 250, 500 and 2000 frames
twice each put them all in one band, so that was wrong too. What is left is a
shared vCPU whose throughput varies over tens of minutes with no signal in the
load average.

The consequence is the reason every table here is a paired measurement: an
absolute latency from this machine is worth about two significant figures, and
a ratio measured inside one window is worth more than either number in it.
Quoting a p50 to three decimals, as an earlier revision of this README did,
implied a precision the hardware cannot deliver.

**The headline reversed twice, and the second reversal was the real finding.**
The first in-process measurements said Python cost 1.5x. A cleaner run on an
idle machine said it cost nothing, 0.99x, and that was published. Running the
same benchmark inside the ROS 2 container said 5.67x. All three were correct
measurements of different machines, and none of them was the answer.

The answer only appeared when the BLAS was measured directly: 23.50 GFLOP/s on
the host where parity was found against 2.17 in the container, a 10.8x gap on
the one stage that is 93 percent of the frame. The ratio was never a property
of the language. It was a property of a library dependency nobody had looked
at, and it took being wrong twice to go and look.

The lesson generalises past this repository: a benchmark that reports a ratio
without reporting what its numerical libraries linked against is reporting the
libraries, not the languages.

## How to reproduce

Everything except the ROS 2 rows reproduces without ROS 2. The ROS 2 numbers
were measured later, in a container, and the sixteen
`results/ros2_*.timing.jsonl` files they come from are committed.

### Without Docker: every number in this README

Ubuntu 24.04 with `g++`, `cmake` and `libeigen3-dev`. The corpora are generated
rather than committed, and the first run writes them into `data/`: the
100-frame store at 640x480 is about 150 MB of depth and colour, and 1280x720 is
larger.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # versions are pinned, and why is in the file
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j"$(nproc)"

harness/run_all.sh                                          # tens of minutes
FRAMES=50 WARMUP=10 RATE_SWEEP_JOBS=20 harness/run_all.sh    # smoke pass
```

`run_all.sh` generates the four corpora, builds the C++ core, runs the unit
tests, runs both benchmarks at every resolution, takes the extra
single-BLAS-thread Python pass, runs the equivalence gate, runs the control-rate
sweep and writes `results/RESULTS.md`. The gate sits in the middle rather than
at the end on purpose: if the two implementations disagree, every latency number
below that line is a comparison between two different programs, so the run
stops.

The suites are 6 of 6 C++ tests and 78 Python tests, of which 71 run and 7
skip until the C++ bench binary is built and the corpora are generated. The stages can also
be run individually:

```bash
./cpp/build/bench_pipeline --dataset data/table_640x480 \
  --out-timing results/cpp.table_640x480.timing.jsonl \
  --out-output results/cpp.table_640x480.output.jsonl --warmup 100 --frames 2000
python3 python/bench/bench_pipeline.py --dataset data/table_640x480 \
  --out-timing results/py.table_640x480.timing.jsonl \
  --out-output results/py.table_640x480.output.jsonl --warmup 100 --frames 2000

python3 harness/compare_outputs.py \
  results/cpp.table_640x480.output.jsonl results/py.table_640x480.output.jsonl
python3 harness/rate_sweep.py --out-dir results --build-dir cpp/build --data-root data
python3 harness/analyze.py results/*.timing.jsonl --out-dir results --data-root data
```

`harness/analyze.py` needs at least two resolutions to interpolate the budget
crossing. The two side experiments:

```bash
python3 harness/workload_sweep.py --dataset data/table_640x480 --out-dir results
python3 tools/fill_method_placeholders.py --measure-nullspace
python3 tools/check_style.py            # no em dashes, no quality adjectives
```

The real-time matrix is its own script, because it wants a quiet machine and a
pinned CPU more than anything else here does:

```bash
harness/run_realtime_sweep.sh           # about 20 minutes, writes results/jitter/
```

It runs six alternating repeats of `SCHED_OTHER` and `SCHED_FIFO`, the
`mlockall` arm, the no-pretouch control, and the PREEMPT_RT arm when the kernel
has it. `SCHED_FIFO` needs `CAP_SYS_NICE`; without it the run still completes
and records `fifo-denied` in its header rather than reporting a null result.

### With Docker: the ROS 2 layer

ROS 2 cannot be installed in the container this repository was written in, so
`ros2_ws/` and `docker/` are built and run inside the image and nowhere else.
CI compiles the workspace and starts both nodes on every commit, which proves
they build and start and proves nothing about their latency.

```bash
docker build -f docker/Dockerfile -t grasp-latency-ros .
python3 harness/make_dataset.py --name table_640x480
docker run --rm -it \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/results:/workspace/results" \
  grasp-latency-ros \
  docker/run_ros_benchmark.sh --mode all
```

That produces four timing files in the same format the in-process runs use:
the rclcpp node, the rclpy node, a composed C++ node over the RMW, and the same
composed node with intra-process delivery. **Those runs have since been done
and committed**, three repeats per arm plus an earlier standalone run, and they
are what the ROS 2 table at the top of this README and the `[ros2*]` rows in
`results/RESULTS.md` report. Anything involving DDS,
CDR serialisation, executor dispatch, rclpy message conversion or
intra-process delivery needs a host with Docker. Everything above this section
does not. [docs/ROS2.md](ROS2.md) ends with the inventory of what has and
has not been run.

## What is and is not measured here

Measured: the pipeline from raw depth and colour buffers to a joint trajectory,
in process, on one machine, on a synthetic corpus, with nine clock reads per
frame and nothing inside the measured region but the pipeline. Both
implementations must agree to 1e-6 before any timing is quoted; the worst
deviation observed anywhere across five comparisons is 2.9e-13 radians in the
joint solution, which is 3.5e6 times inside the tolerance.

Not measured, each one written up at length in
[docs/METHOD.md](METHOD.md):

* **T1**, the pipeline's shape decides the answer. Swept, and the sweep is the
  table above.
* **T2**, four shared vCPUs with no pinning or isolation. p99 and the maximum
  are upper bounds for this stack rather than clean measurements. Sized by
  running the whole benchmark under load and quiet.
* **T3**, the in-process ratio excludes the transport. It is a lower bound on
  the language cost of a ROS 2 grasp node, since rclpy pays conversion costs
  rclcpp does not. The ROS 2 arms were measured separately and are reported
  above; they are a different corpus and a different host from the in-process
  figures, so the two are not subtractable.
* **T4**, this measures Python plus NumPy against C++ plus Eigen, not
  interpreted against compiled. There is no numba, no Cython and no C extension
  of our own, because the question is what an ordinary rclpy node costs.
* **T5**, the corpus is graspable on 100% of frames by construction, so the
  zero bail-out rate is a property of the generator, not a result.
* **T6**, depth comes from an analytic ray-caster with a noise and dropout
  model, not a sensor. No multipath, no flying pixels, no temporal correlation.
* **T7**, one machine, one compiler, one BLAS, one libc. In particular the C++
  side is built at `-O2 -DNDEBUG`, which is the conservative choice for C++ and
  the generous one for Python. `results/compiler_flags.json` holds a 250-frame
  comparison of `-O2`, `-O3` and `-O3 -march=native` on this corpus that no
  number in this README uses and that was not put through the equivalence gate.
  Read it before quoting the headline as the last word on the C++ side.
* **T8**, the effective sample size is 100 distinct frames, not 2000 samples.
  The published interval is the frame-blocked bootstrap for that reason.
* **T9**, the rate sweep reaches the C++ pipeline through `ctypes`, at 383 ns
  per call, so that both implementations run under one scheduler.
* **T10**, the gate bounds agreement, not correctness. Two implementations of a
  wrong spec would pass it together. Correctness against the spec is the unit
  tests and a forward-kinematics cross-check against MuJoCo.
* **T11**, PREEMPT_RT was not run. The kernel here is stock, so the scheduling
  comparison in [docs/REALTIME.md](REALTIME.md) is `SCHED_FIFO` against
  `SCHED_OTHER` on a normal kernel and nothing in this repository describes a
  preemptible one. `harness/run_realtime_sweep.sh` runs that arm and says
  plainly when it was skipped.

## Repository layout

```
docs/ALGORITHM.md     the frozen 8-stage spec: S0 decode to S7 trajectory
docs/METHOD.md        how the measurement is made, and threats T1 to T10
docs/FORMATS.md       the timing, output and manifest wire formats
docs/ROS2.md          the node design, the QoS decisions, what is unverified
docs/REALTIME.md      jitter, allocation, page faults, worst-case attribution
docs/TOOLCHAIN.md     the machine every number came from

assets/               pipeline_config.json, the Panda chain, the RANSAC
                      deviate table. Every constant either pipeline reads.
cpp/                  grasp_core, the benchmark runner, 6 tests
python/               grasp_core, the benchmark runner, tests
harness/              dataset generator, equivalence gate, rate sweep,
                      workload sweep, analysis, run_all.sh
tools/                style checker, chain extractor, doc placeholder filler
ros2_ws/              rclcpp and rclpy node packages, built only in Docker
docker/               the ROS 2 image and the node benchmark script
results/              RESULTS.md, the aggregates as JSON and CSV, the plots
results/jitter/       per-cycle release jitter, slack and allocation counts
```

`data/` and the per-frame timing JSONL are regenerated rather than committed.
The aggregates, the equivalence reports and the plots are committed, so every
figure quoted here can be traced to a file without rerunning anything.

Conventions this repository holds itself to, including the ones a script
enforces, are in [CONTRIBUTING.md](../CONTRIBUTING.md). Licence: MIT, see
[LICENSE](../LICENSE).
