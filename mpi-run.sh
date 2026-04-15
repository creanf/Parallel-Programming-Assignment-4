filename=$1
nodes=$2
tasks=$3
minutes=$4
queue=$5
gpu=$6

sbatch -N "$nodes" -n "$tasks" -t "$minutes" --partition="$queue" --gres=gpu:"$gpu" ./mpi-batch.sh "$filename" 30 64
