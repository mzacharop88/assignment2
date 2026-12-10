# Slurm and MPI words, side by side

| word | what it is | on Aristotle `rome` |
|---|---|---|
| **node** | one computer of the cluster | 128 cores, 256 GB or 1 TB |
| **socket** | one processor chip on the node | 2 per node (AMD EPYC 7662), 64 cores each |
| **core** | one execution unit | 128 per node |
| **CPU** (in Slurm) | what Slurm counts and hands out: a core, or a hardware thread where SMT is on | SMT is off: 1 CPU = 1 core |
| **task** | one process that Slurm starts | one **MPI process** (one **rank**) |
| **thread** | a flow of execution inside a process; shares its memory | e.g. MPICH's progress thread, OpenMP threads |
| **job** | what `sbatch` submits: an allocation of nodes/CPUs for some time | `#SBATCH` lines ask for it |
| **job step** | one `srun` inside a job; Slurm records each one | `sacct -j <job>` lists them |
| **partition** | a queue of similar nodes | `rome`, `batch`, `gpu`, ... |
| **QoS** | the limits that apply | `rome-qos`: at least 8 CPUs per job, at most 1024 per user |

## The options that shape a job

| option | means | example |
|---|---|---|
| `--nodes=N` | on N nodes | `--nodes=4` |
| `--ntasks=T` | T processes (MPI ranks) in all | `--ntasks=128` |
| `--ntasks-per-node=M` | M processes on each node | `--nodes=4 --ntasks-per-node=32` = 128 ranks |
| `--cpus-per-task=C` | C cores for each process (for its threads) | `--cpus-per-task=2`: the rank's main thread and its progress thread |
| `--mem-per-cpu=X` | memory per CPU | `--mem-per-cpu=1G` |
| `--time=H:MM:SS` | the limit; the job is killed after it | `--time=00:20:00` |
| `--exclusive` | whole nodes, no other jobs on them | waits long on a busy cluster |
| `--distribution=block` / `cyclic` | ranks 0, 1, 2, ... fill a node first / go round the nodes | block: neighbors share a node; cyclic: every ring link crosses the network |

**Cores in a job = tasks x cpus-per-task.** 64 tasks with 2 CPUs each and 128 tasks
with 1 CPU each both hold 128 cores: the first runs 64 MPI processes (each with a
spare core, e.g. for a progress thread), the second 128.

## Launching

- `sbatch job.sh`: submit; `squeue -u $USER`: watch; `scancel <job>`: cancel.
- `srun ./prog`: start the job's tasks, each with its `--cpus-per-task` cores.
  Each `srun` is a job step. `srun` does not inherit `--cpus-per-task` from
  `sbatch` by itself: `env.sh` passes it on (`SRUN_CPUS_PER_TASK`) and sets
  `SLURM_MPI_TYPE=pmi2` for MVAPICH.
- `mpiexec`/`mpirun`: MPI's own launchers. Do not use them for measured runs:
  Slurm then records one task per node, not your processes.
- `sacct -j <job> -o JobID,Elapsed,NTasks,MaxRSS,State`: what ran, how long, memory.
- `seff <job>`: CPU and memory efficiency (what the administrators look at).
