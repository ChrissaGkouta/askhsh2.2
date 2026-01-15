CC = gcc
CFLAGS = -O3 -fopenmp -Wall
TARGET = spmv_omp

all: $(TARGET)

$(TARGET): spmv_omp.c
	$(CC) $(CFLAGS) -o $(TARGET) spmv_omp.c

clean:
	rm -f $(TARGET)