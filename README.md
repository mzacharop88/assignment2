# Parallel & Distributed Computer Systems 2026
# Homework 2
# The k Nearest Neighbors of Everyone, with MPI

## Deadline: Wednesday, December 23, 2026, 23:59

Which points are the nearest to a given point? This question, the
[*k nearest neighbors*](https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm)
(kNN) problem, sits under a lot of computing: classification
(label a new image by the labels of the images most like it),
recommendation (people who saw this movie may also like...), searching
images, text and sound by similarity, finding duplicates and outliers,
and building graphs from data, such as the MNIST graph in
Homework 1. See also
[nearest neighbor search](https://en.wikipedia.org/wiki/Nearest_neighbor_search).

## The problem

You are given $n$ points $x_1, \ldots, x_n$ in $\mathbb{R}^d$. For
every point $x_i$, find the $k$ points $x_j$, $j \ne i$, nearest to it,
in the Euclidean distance

$$
\Vert x_i - x_j \Vert = \Big( \sum_{t=1}^{d} (x_{it} - x_{jt})^2 \Big)^{1/2}.
$$

This is the *all-kNN* problem: every point is a query, and every point
is a candidate neighbor. Use **$k = 10$**.

## A cluster instead of a computer

The direct computation is $n^2$ distances. Now suppose the data set is
too large for the memory of one computer. You load it in chunks that
fit: compute the distances between the points of one chunk and those of
another, keep for each point the $k$ smallest found so far, load the
next chunk, and so on. This works, but it is slow: most of the time goes
to reading chunks from the disk, and only one computer is computing.

Use a cluster instead. Split the points among $p$ processes, each with
its own memory, so that every process keeps its share of the data in
RAM. Each process must still see every other point, so the shares of
data have to travel among the processes.

## What to implement (C/C++ and MPI)

**Part 1: hide the communication.** Implement the brute-force all-kNN
algorithm in C or C++ with [MPI](https://www.mpi-forum.org/docs/).
**Hide the cost of communication behind the computation:** while a
process computes on data it has, the data it needs next should already
be on its way. Measure how much of the communication you managed to
hide.

Post the receive and the send before you compute, and wait for them
after: this is the first step, but on its own it hides little. Who
moves the data while your process computes? Not the network card on its
own: a large message needs a few exchanges between the two MPI
libraries (*may I send?*, *yes, here is where*) before the card can
copy it, and in most MPI libraries these happen only while the process
is inside an MPI call. During a long matrix product there is none, so
the message waits for `MPI_Wait`. The clean way out is a *progress
thread*: the MPI library starts a thread of its own, on a core of its
own, that keeps the messages moving while your process computes. On
Aristotle, MVAPICH (an MPICH) has one: start MPI with
`MPI_Init_thread(..., MPI_THREAD_MULTIPLE, ...)`, ask Slurm for two
cores per process (`--cpus-per-task=2`), and turn the thread on with
the variable `MPIR_CVAR_ASYNC_PROGRESS=1` (see the batch script
below). Run with the thread on and off, and see what changes. The
thread costs a core: would that core do better as one more process?
Do not call `MPI_Test` in your computation just to push the messages
along.

**Part 2: use the symmetry.** The distance is symmetric,
$\Vert x_i - x_j \Vert = \Vert x_j - x_i \Vert$, but in Part 1 each
distance is computed twice: once by the process that keeps $x_i$, and
once by the process that keeps $x_j$. Compute each distance only once.
The process that computes $\Vert x_i - x_j \Vert$ learns something
about both points. If it keeps $x_i$ but not $x_j$, what it learns
about $x_j$ must be sent to the process that keeps $x_j$.

Do it the simple way first: every process keeps the $k$ best found so
far for *all* $n$ points, and only the data travel, as in Part 1. At
the end, merge the partial answers. Merging two candidate lists into
the $k$ best is associative and commutative, so one MPI reduction with
an operation of your own
([`MPI_Op_create`](https://www.mpich.org/static/docs/latest/www3/MPI_Op_create.html))
can leave each process with the final answers for its own points. How
much faster is Part 2 than Part 1, and why not twice?

**Part 3: do better.** Part 2 needs memory for all $n$ points in every
process, and its reduction comes at the end, where nothing can hide it.
Compute each distance once, and let the answers travel with the data:
each process updates the $k$ best of its own points and of the points
it has received, and passes the received points on together with their
$k$ best. At the end, the answers return to the processes that keep
their points. Keep in memory only your own share and the points in
transit, and keep the communication hidden. Compare with Part 2 in
time, memory, and communication, and in how each changes as $n$ and
$p$ grow.

You may use: 
 * A BLAS library for the arithmetic, but not a library that
computes nearest neighbors.
 * A library for computing quickselect or quicksort algorithms.
 * A library for reading and writing HDF5 files, such as
   [HDF5](https://www.hdfgroup.org/solutions/hdf5/).
 * A library for reading and writing `.mat` files, such as
   [MATIO](https://sourceforge.net/projects/matio/).

**Two hints.** The squared distances between a block of points $X$ and
a block $Y$ are $\Vert x\Vert^2 + \Vert y\Vert^2 - 2\thinspace x^{\mathsf{T}} y$:
the last term, for all pairs at once, is one matrix product, which a
BLAS library computes many times faster than loops. The formula loses
accuracy for nearly equal points, and can even give a small negative
number: treat it as 0. And compare squared distances: the square root
is needed only for the output.

## Output

For each data set, a MATLAB file (`.mat`) with two $n \times k$
matrices:

- `idx`: row $i$ holds the indices of the $k$ nearest neighbors of
  $x_i$ (1-based, as in MATLAB), in increasing distance;
- `dist`: the corresponding distances $\Vert x_i - x_j \Vert$.

When several points are at the same distance, any choice among them is
correct. `write_knn` in [`starter/knnio.c`](starter/knnio.c) writes this
file. Keep the outputs in your scratch directory on Aristotle; commit
only the one for your personal data set (below): the others are too
large for a repository.

This output is a graph: link each point to its $k$ neighbors, and
weigh the links by the distances, as in the *Afterthought* of
Homework 1. Feed it to your graph t-SNE from Homework 1 and you can see
your data.

## The data

Three data sets, on Aristotle in `/mnt/apps/share/pds-data/`, in
the format of Homework 1 (MAT v7.3; read them with the same code):

| file | points $n$ | dimension $d$ | in memory | what |
|---|---|---|---|---|
| `mnist.mat` | 70,000 | 784 | 0.44 GB | handwritten digits, $28 \times 28$ gray levels |
| `sift1m.mat` | 1,000,000 | 128 | 1 GB | SIFT image descriptors [1] |
| `gist1m.mat` | 1,000,000 | 960 | 7.7 GB | GIST image descriptors [1] |

Each holds `X`, a $d \times n$ matrix of doubles (point $i$ is column
$i$: contiguous in memory), and `label` ($n$ integers, the digit for
MNIST, 0 otherwise). Do not copy them: read them where they are. Each
process should read only its own points; matio can read part of a
matrix, and `read_share` in [`starter/knnio.c`](starter/knnio.c) does
just that.

**Your own data set.** A fourth data set is yours alone: $n = 2^{19} =
524{,}288$ points in $d = 64$ dimensions, generated from your student
ID number (AEM) as the seed. Coordinate $j$ of point $i$ (both from 0)
is

```c
static uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

double coord(uint64_t aem, int64_t i, int64_t j, int64_t d) {
  uint64_t key = splitmix64(aem);
  return (splitmix64(key + (uint64_t)i * d + j) >> 11) * 0x1.0p-53;
}
```

Each process generates its own points; there is no file to read
(`personal_share` in [`starter/knnio.c`](starter/knnio.c)).

## Getting started on Aristotle

You run on Aristotle, the cluster of the university; read its
[documentation](https://hpc.it.auth.gr).

1. **Account.** Activate yours at
   <https://myaccount.auth.gr/pr/application/view/120>, with your
   university credentials.
2. **Log in** with `ssh <username>@aristotle.it.auth.gr`, from the
   university network or through its VPN. Set up an ssh key, so you do
   not type your password every time.
3. **Your repository.** Click *Use this template* on this repository's
   GitHub page to make your own, and clone it on Aristotle. Then
   **compile** on the login node, after you set up the tools: a C
   compiler, MVAPICH (MPI), matio, and OpenBLAS that work together.
   One line loads them and tells the compiler where they are:

   ```
   source /mnt/apps/share/pds-data/sw/env.sh
   cd starter && make
   sbatch job.sh
   ```

   The [`starter/`](starter/) reads your share of the data, generates
   your personal data set, and writes the output in the format above;
   `job.sh` runs it on 16 processes. Start from its `Makefile` and
   `job.sh` for your own code.

4. **Run** in batch jobs only: never on the login node. Use the
   partition `rome` (17 nodes of 128 AMD cores, InfiniBand), or `batch`
   (20 nodes of 20 Intel cores) to test small cases. A batch script that
   runs 64 processes of 2 cores each, wherever Slurm finds room:

   ```
   #!/bin/bash -l
   #SBATCH --partition=rome
   #SBATCH --ntasks=64
   #SBATCH --cpus-per-task=2
   #SBATCH --mem-per-cpu=1G
   #SBATCH --time=00:20:00
   source /mnt/apps/share/pds-data/sw/env.sh
   export MPIR_CVAR_ASYNC_PROGRESS=1     # MPI's progress thread: 1 on, 0 off
   srun ./knn sift1m 3                   # your program, your arguments
   ```

   `env.sh` also hands your `--cpus-per-task` on to `srun` (which does
   not inherit it), and keeps OpenBLAS to one thread. Submit the script
   with `sbatch`, watch it with `squeue -u $USER`. [`slurm.md`](slurm.md)
   explains the words: a *task* is a process, and a job holds tasks
   $\times$ cpus per task cores. We cannot have whole nodes to
   ourselves: your processes share the nodes with other jobs, and your
   times will vary. Run each case more than once, if you can afford it,
   and report what you see.
5. **Files.** Your home directory has 20 GB; `$SCRATCH` has more, but
   files there are deleted after 30 days.

## Measuring, and showing that you did

Run on Aristotle, in batch jobs, and start your program with `srun`
(not `mpirun`): each `srun` is a *job step*, and Slurm keeps a record of
it, who ran it, where, on how many processes, and for how long. **One
run per step:** a step that reads the data, computes once, and writes
the output. Ask only for the processes and memory you use: the
administrators cancel jobs that waste what they hold.

Put every time you report, in the report, the slides, and the plots, in
a file `times.csv` in your repository, one line per run:

```
job,step,data,part,p,thread,total
2812345,0,sift1m,1,64,1,41.7
2812345,1,sift1m,2,64,1,25.3
```

- `job`, `step`: the Slurm job and step of the run (`$SLURM_JOB_ID`,
  `$SLURM_STEP_ID`; your program can print them);
- `data`: `mnist`, `sift1m`, `gist1m`, or `personal`;
- `part`: 1, 2, or 3;
- `p`: the number of MPI processes;
- `thread`: 1 if MPI's progress thread was on, 0 if not;
- `total`: the time, in seconds, from the start of the computation to
  the last process finishing (without reading the data); more columns
  after these are welcome.

We check every line against Slurm's records. Commit the output for your
personal data set, `knn-personal.mat`, to the repository; we check it
against your data set.

**What to measure, at least:** (on `rome`, never more than 128 cores
in a job)

- all three parts on `mnist`, `sift1m`, and your personal data set, and
  Part 3 on `gist1m`, with 64 processes of 2 cores each, the progress
  thread on;
- on your personal data set, all three parts as $p$ grows: 8, 16, 32,
  64 processes of 2 cores each;
- on your personal data set, Part 1 on the same 128 cores three ways:
  64 processes with the progress thread, 64 without it, and 128
  processes of 1 core without it. How much of the communication does
  each hide, and which is fastest?
- Part 3 on your personal data set with 64 processes, five times: how
  much do the times vary on a shared cluster?
- for Part 1, how much of the communication you hide: for example, the
  time to compute alone, to communicate alone, and both;
- the memory each process uses in Parts 2 and 3 (Slurm reports it:
  `sacct -j <job> -o JobID,MaxRSS`).

The cluster is shared by everyone. Ask for what you use, and no more:
whole nodes are not for us. Run `gist1m` when your code is correct and
fast on the others, and only once: it takes several minutes on 128
cores.

## Times to beat

We solved the same problem with a short MPI program built on the exact
(brute-force) search of the [FAISS](https://github.com/facebookresearch/faiss)
library. It hides no communication, and it computes in single
precision. On Aristotle, 128 processes on the `rome` nodes that Slurm
gave us, shared with other jobs:

| data | time |
|---|---|
| `mnist` | 1.9 s |
| `sift1m` | 171 s |
| `gist1m` | 381 s |

Can you beat it? If not, say why.

## AI assistants, and what you should take away

Use them, as in Homework 1. But **save the whole dialog** with every
assistant you use, every prompt and every answer, in the folder `ai/`
of your repository, next to your code. We read it: a dialog shows
how you worked, what you asked, and what you caught.

The code is not the point; what you learn is. When you are done, you
should be able to explain, without notes:

- what each process sends, receives, and keeps at every step, and how
  much memory it needs;
- how your code overlaps communication with computation, and how you
  know that it does;
- how Parts 2 and 3 compute each distance once, and what each sends
  where, when, and why;
- what limits your speedup as $p$ grows, and when the communication
  can no longer be hidden.

**In class**, we may ask you to change your code on the spot and to
explain any number in your report.

## What to submit

- A **4-page report** (PDF): your design for each part (what each
  process sends, receives, and keeps, and when), and the analysis of
  your measurements.
- A **link to your GitHub repository**, made from this template, with:
  - your source code, with a `Makefile` and the batch scripts you ran;
  - `times.csv`, and the scripts that make your plots and tables from
    it;
  - `knn-personal.mat`, the output for your personal data set;
  - `ai/`, the dialogs with every AI assistant you used.
- A **5-slide presentation** to give *LIVE* in class in 4 minutes or
  less. Be ready to explain any part of your code.
- This is **individual** work. Cite any external sources you used,
  including AI assistants: say for what, and what they got wrong that
  you had to catch.

## Afterthought

Must we compute all $n^2$ distances? In the plane, no: a quadtree, like
the one in Homework 1, rules out whole cells of points that are too far
to matter, and in a few dimensions so do its relatives, such as the
[k-d tree](https://en.wikipedia.org/wiki/K-d_tree). In hundreds of
dimensions they help much less. There, the distances from a point to
all others are nearly equal, so a query can rule out few cells and
ends up visiting most of them. This is one face of the
[curse of dimensionality](https://en.wikipedia.org/wiki/Curse_of_dimensionality).

## References

[1] H. Jégou, M. Douze, and C. Schmid. Product quantization for nearest
neighbor search. *IEEE Transactions on Pattern Analysis and Machine
Intelligence*, 33(1):117–128, 2011. Data: <http://corpus-texmex.irisa.fr/>
