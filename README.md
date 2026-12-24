# ros2-grasp-latency

The same robot grasping code, written in C++ and in Python, timed to see what Python costs when a camera sends 30 frames a second.

[![Two simulated robot arms play whack-a-mole. The Python arm reacts late and misses about half, the C++ arm hits most](media/whack_a_mole.webp)](media/whack_a_mole.mp4)

[Watch it with sound](media/whack_a_mole.mp4). The game is simulated and was made for this clip. The delays are real: each arm only sees the newest frame its program had finished, replayed from one saved run ([Python](results/ros2_py.rep3.timing.jsonl), [C++](results/ros2_cpp.rep2.rep3.timing.jsonl)). Both ran in their own process, and both are the middle run of three. This is the first of five rounds. Over all five, Python hit 5 to 7 of 13 and C++ 11 or 12.

## What was found

Setup: one arm64 machine, a ROS 2 Jazzy Linux container, and NumPy using the basic "reference" BLAS (its maths library). Synthetic 640x480 frames, 2100 sent at 30 a second per run, first 100 not counted, three runs each.

| ROS 2 node | frames dropped, 3 runs | median time, camera to result |
| :--- | ---: | ---: |
| C++, sharing a process with the camera sender | 0.0, 0.0, 0.0% | 27 ms |
| C++, same, passing frames without copying | 0.0, 0.0, 0.0% | 28 ms |
| C++, in its own process | 6.3, 15.9, 33.1% | 25 ms |
| Python, in its own process | 77.8, 78.2, 85.8% | 281 ms |

C++ dropped nothing only when it shared a process with the sender. Run the same way as Python, it dropped some too. Times are pooled over the three runs.

Without ROS 2, in the same container over 2000 frames, the median was 35.6 ms for C++ and 201.8 ms for Python (5.67x). Both must give the same answer before timing counts; the largest difference in that run was 2.45e-13.

**Likely cause, not proven: the maths library.** On the biggest step's calculation, the container's reference BLAS ran at 2.17 GFLOP/s, and OpenBLAS on an x86 machine ran at 23.50. Processor and NumPy version differ too. The fair test, OpenBLAS inside the same container, has not been run. On the x86 machine with OpenBLAS, direct-call medians were 47.7 ms for C++ and 47.2 ms for Python.

![Time spent in each step of the median frame](results/stage_breakdown.png)

*Time per step on the x86 machine with the faster maths library, where the two were about level. The frame drops above come from the arm64 setup.*

## How to run it

Tested on an Apple silicon Mac with Python 3.11, CMake and Eigen 3.4.0 (if CMake cannot find Eigen, set `CMAKE_PREFIX_PATH`). This checks that everything runs; it does not give quotable timings. It generates about 850 MB of data.

```bash
git clone https://github.com/abyyworld/ros2-grasp-latency
cd ros2-grasp-latency
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --target bench_pipeline test_cluster test_kinematics test_no_allocation test_pipeline test_plane test_trajectory
SKIP_BUILD=1 OUT_DIR=results-mine FRAMES=50 WARMUP=10 RATE_SWEEP_JOBS=20 harness/run_all.sh
```

It runs 6 C++ and 78 Python tests and the same-answer check, writing to `results-mine/`. The timing-jitter tool is Linux only, so the Mac build leaves it out.

The Linux and Docker (ROS 2) commands are in [docs/details.md](docs/details.md#how-to-reproduce). They were not re-run for this page.

## What is real and what isn't

- **Made up:** a program draws the camera frames of a table and adds noise. No real camera or robot. The arm is a model of a Franka Panda, and nothing moves.
- **Real:** timings from real computers, read from the committed result files, not re-measured.
- Only 100 different frames, repeated.
- Python means plain NumPy, no Numba, Cython or custom C.
- C++ is built with `-O2`, not stronger flags.
- Real-time Linux (PREEMPT_RT) was not tried.
- `results/RESULTS.md` lists the ROS 2 rows under the x86 machine's header, although they were run in the arm64 container.

More: [full write-up](docs/details.md), [method and its weak points](docs/METHOD.md), [ROS 2 notes](docs/ROS2.md).

## Credits and licence

MIT, see [LICENSE](LICENSE). The Franka Panda model files keep their own licences: BSD-3-Clause (MoveIt resources) and Apache-2.0 (MuJoCo Menagerie), see [assets/franka/PROVENANCE.md](assets/franka/PROVENANCE.md).
