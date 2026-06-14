NVCC = nvcc
TARGET = vector_add
SRC = vector_add.cu

NVCC_FLAGS = -O3 -std=c++17

all:
	$(NVCC) $(NVCC_FLAGS) -gencode arch=compute_90,code=compute_90 $(SRC) -o $(TARGET)

run: all
	./$(TARGET)

clean:
	rm -f $(TARGET) results.csv