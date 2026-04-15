#include<mpi.h>
#include<stdio.h>
#include<stdlib.h>
#include<unistd.h>
#include<stdbool.h>
#include<math.h>
#include<cuda.h>
#include<cuda_runtime.h>

#define GRID_SIZE 16384
#define THREADS_PER_BLOCK 1024
#define HALO_SIZE 64

extern "C" 
{
void gpu_for_stencil(int *x_partition, int *y_partition, int partition_size, int halo_size, int world_size, int world_rank);
}

__global__ void stencil_1d(int *x_partition, int *y_partition, int partition_size, int halo_size, int world_rank, int world_size) {
	__shared__ int temp[THREADS_PER_BLOCK + 2 * HALO_SIZE];
	 int gindex = threadIdx.x + blockIdx.x * blockDim.x;
	 int lindex = threadIdx.x + halo_size;
	 for (int i = gindex + halo_size; i < partition_size + halo_size; i += GRID_SIZE * THREADS_PER_BLOCK) {
	 	temp[lindex] = x_partition[i];
	 	if (threadIdx.x < halo_size) {
	 		if (i - halo_size < 0 && world_rank == 0) {
	 			temp[lindex - halo_size] = 0;
	 		}
	 		else {
	 			temp[lindex - halo_size] = x_partition[i - halo_size];
	 		}
	 		if (i + halo_size >= partition_size + halo_size && world_rank  == world_size - 1){
	 			temp[lindex + THREADS_PER_BLOCK] = 0;
	 		}
	 		else {
	 			temp[lindex + THREADS_PER_BLOCK] = x_partition[i + THREADS_PER_BLOCK];
	 		}
	 	}
		 __syncthreads();
		int result = 0;
		 for (int offset = -halo_size ; offset <= halo_size ; offset++)
			 result += temp[lindex + offset];
		 // Store the result
		 y_partition[i] = result;
		 __syncthreads();
	 }
}

void gpu_for_stencil(int *x_partition, int *y_partition, int partition_size, int halo_size, int world_size, int world_rank) {
	int device_count;
	cudaGetDeviceCount(&device_count);
	cudaSetDevice(world_rank % device_count);

	cudaMemPrefetchAsync(x_partition, (partition_size + 2 * halo_size) * (size_t)sizeof(int), world_rank % device_count, NULL);
	cudaMemPrefetchAsync(y_partition, (partition_size + 2 * halo_size) * (size_t)sizeof(int), world_rank % device_count, NULL);

	int name_len;
	int device_num;
	char processor_name[1000];
    MPI_Get_processor_name(processor_name, &name_len);
    cudaGetDevice(&device_num);

    printf("Rank %d is running on node: %s on device: %d", world_rank, processor_name, device_num);

	stencil_1d<<<GRID_SIZE,THREADS_PER_BLOCK>>> (x_partition, y_partition, partition_size, halo_size, world_rank, world_size);

	cudaDeviceSynchronize();
}


