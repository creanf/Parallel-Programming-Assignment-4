CUDA_INC=/usr/local/cuda-11.0/targets/ppc64le-linux/include
MPI_INC=/opt/ibm/spectrum_mpi/include
INC =-I$(CUDA_INC) -I$(MPI_INC)

mpi:
	mpixlc -O3 1d-stencil-strided.c -o 1d-stencil-strided

mpi-cuda: 1d-stencil-strided.c 1d-stencil-strided.cu
	mpixlc -O3 $(INC) 1d-stencil-strided.c -c -o 1d-stencil-strided-xlc.o
	nvcc -O3 -arch=sm_70 $(INC) 1d-stencil-strided.cu -c -o 1d-stencil-strided-nvcc.o
	mpixlc -O3 $(INC) 1d-stencil-strided-xlc.o 1d-stencil-strided-nvcc.o -o 1d-stencil-strided-exe -L/usr/local/cuda-11.2/lib64/ -lcudadevrt -lcudart -lstdc++ 
