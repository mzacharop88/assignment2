# The starter: input and output for the data, and a first MPI test.
# On Aristotle, first:  source /mnt/apps/share/pds-data/sw/env.sh
#   make && sbatch job.sh
CC     = mpicc
CFLAGS ?= -O3 -Wall
LDLIBS  = -lmatio -lhdf5 -lopenblas -lm

readdata: readdata.c knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ readdata.c knnio.c $(LDLIBS)

clean:
	rm -f readdata
.PHONY: clean
