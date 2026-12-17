# The starter: input and output for the data, and a first MPI test.
# On Aristotle, first:  source /mnt/apps/share/pds-data/sw/env.sh
#   make && sbatch job.sh
CC     = mpicc
CFLAGS ?= -O3 -Wall
LDLIBS  = -lmatio -lhdf5 -lopenblas -lm

all: readdata knn_part1 knn_part2 knn_part3

readdata: readdata.c knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ readdata.c knnio.c $(LDLIBS)

knn_part1: knn_part1.c knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn_part1.c knnio.c $(LDLIBS)

knn_part2: knn_part2.c knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn_part2.c knnio.c $(LDLIBS)

knn_part3: knn_part3.c knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn_part3.c knnio.c $(LDLIBS)

clean:
	rm -f readdata knn_part1 knn_part2 knn_part3

.PHONY: all clean
