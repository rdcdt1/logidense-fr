# RAM-safe build of causal-conv1d for the WSL eval env.
# MAX_JOBS=2 keeps compilation inside the 10GB WSL RAM alongside the eval.
# Full explicit PATH (no $ variables) so PowerShell cannot mangle it.
wsl -d Debian -u root -- bash -lc 'export PATH=/home/rdcdt/ldf-venv/bin:/usr/local/cuda-13.1/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_HOME=/usr/local/cuda-13.1 CC=/usr/bin/gcc CXX=/usr/bin/g++ MAX_JOBS=2 && TORCH_CUDA_ARCH_LIST=8.9 pip install causal-conv1d --no-build-isolation'