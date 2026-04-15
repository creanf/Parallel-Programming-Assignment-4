#include <mpi.h>
#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>

typedef unsigned long long ticks;

// IBM POWER9 System clock with 512MHZ resolution.
static __inline__ ticks getticks(void)
{
  unsigned int tbl, tbu0, tbu1;

  do {
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
    __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
    __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
  } while (tbu0 != tbu1);

  return (((unsigned long long)tbu0) << 32) | tbl;
}

extern void gpu_for_stencil(int *x_partition, int *y_partition, int partition_size, int halo_size, int world_size, int world_rank);



//FIXME: USE MPI_Isend and MPI_Irecv
void fill_halo(int world_rank, int world_size, int *x_partition, int partition_size, int halo_size) {
    MPI_Status status;
    MPI_Request reqs[4];

    // Neighbors
    int left = world_rank - 1;
    int right = world_rank + 1;

    int tag_to_right = 11;
    int tag_to_left = 22;

    int req_count = 0;

    if (world_rank < world_size - 1) {
	 MPI_Isend(&x_partition[partition_size], halo_size, MPI_INT, right, tag_to_right, MPI_COMM_WORLD, &reqs[req_count++]);
         MPI_Irecv(&x_partition[partition_size + halo_size], halo_size, MPI_INT, right, tag_to_left, MPI_COMM_WORLD, &reqs[req_count++]);
 
    }

    if (world_rank > 0) {
       
	 MPI_Isend(&x_partition[halo_size], halo_size, MPI_INT, left, tag_to_left, MPI_COMM_WORLD, &reqs[req_count++]);
         MPI_Irecv(&x_partition[0], halo_size, MPI_INT, left, tag_to_right, MPI_COMM_WORLD, &reqs[req_count++]);
 
    }
    
    MPI_Waitall(req_count, reqs, MPI_STATUSES_IGNORE);
}

int main(int argc, char **argv) {
  MPI_Init( &argc, &argv);
  if (argc != 3) {
	printf("check arguments");
	return 1;
   }	
  // Get the number of processes
  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
 
  // Get the rank of the process
  int world_rank; // = deviceCount (actual)
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

  // - - - - - - - INITIALIZATION - - - - - - -
  
  unsigned int N = 1<<atoi(argv[1]); // 30 for strong scaling, 24 for weak scaling
  
  int *x;
  int *y;
  
  ticks start = 0;
  ticks finish = 0;

  int* x_partition;
  int* y_partition;

  int partition_size = N / world_size;
  int halo_size = atoi(argv[2]); // 64 always

 //MPI_Alloc_mem((partition_size + 2 * halo_size) * sizeof(int), MPI_INFO_NULL, &x_partition);
//MPI_Alloc_mem((partition_size + 2 * halo_size) * sizeof(int), MPI_INFO_NULL, &y_partition);
//using cudamalloc instead, makes way more sense for this case
	cudaMallocManaged((void**)&x_partition, (size_t)(partition_size + 2 * halo_size)*sizeof(int), cudaMemAttachGlobal);
	cudaMallocManaged((void**)&y_partition, (size_t)(partition_size + 2 * halo_size)*sizeof(int), cudaMemAttachGlobal);

  if (world_rank == 0) {
 	 MPI_Alloc_mem(N * sizeof(int), MPI_INFO_NULL, &x);
 	 MPI_Alloc_mem(N * sizeof(int), MPI_INFO_NULL, &y);
	 
	 // initialize x and y arrays on the host
	 for (int i = 0; i < N; i++) {
	   x[i] = 1;
	   y[i] = 0;
	 }
  }

  // Barrier to sync
  MPI_Barrier(MPI_COMM_WORLD);

  if (world_rank == 0) {
  	start = getticks();
  }

  MPI_Scatter(x, partition_size, MPI_INT, &x_partition[halo_size], partition_size, MPI_INT, 0, MPI_COMM_WORLD); // 0: the rank that does the scatter AKA the source

  // - - - - - - - - RUN STENCIL - - - - - - - -

  fill_halo(world_rank, world_size, x_partition, partition_size, halo_size);
  gpu_for_stencil(x_partition, y_partition, partition_size, halo_size, world_size, world_rank);

  // - - - - - - - - - SYNC - - - - - - - - - -
  
  MPI_Barrier(MPI_COMM_WORLD);

  MPI_Gather(&y_partition[halo_size], partition_size, MPI_INT, y, partition_size, MPI_INT, 0, MPI_COMM_WORLD);

  if (world_rank == 0) {
	   finish = getticks();

	   printf("MPI run time: %lf seconds \n", (double)(finish - start) / (double)512000000.0);

	   printf("config - Ranks = %d | Nodes = %d | halo = %d | n = 2^%d", world_size, (world_size > 32 ? world_size/32 : 1), halo_size, atoi(argv[1]));

	   // - - - - - - CHECK FOR ERRORS - - - - - - -
	   
	   int expected = 2 * halo_size + 1;
	   int error_count = 0;
	   for (int i = halo_size; i < N - halo_size; ++i) {
			if (y[i] != expected) {
				++error_count;
			}
	   }

	   if (error_count == 0) {
			printf("Success.");
	   }
	   else {
	   	    printf("Error count: %d\n", error_count);
	   }
   }


  cudaFree(x_partition);
  cudaFree(y_partition);

  // Finalize the MPI environment.
  MPI_Finalize();

  return 0;
}
