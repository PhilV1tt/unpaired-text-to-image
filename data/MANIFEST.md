# Data

Nothing in this folder is committed except this file. The dataset lives on the Spark
(`ssh spark`) in `/data/personal/datasets/mpi3d`, never in the repo.

## mpi3d_real.npz

- Source: MPI3D-real, Gondal et al., NeurIPS 2019. Official repo:
  https://github.com/rr-learning/disentanglement_dataset (its README gives the layout,
  the license and the download link below).
- License: Creative Commons Attribution 4.0 International (CC BY 4.0). Cite the paper.
- Size: 12,740,198,762 bytes (12.7 GB), from the `Content-Length` of the link on 2026-11-28.
- SHA-256 of the downloaded file, computed on 2026-11-28:
  `e7d8f6082db96468f2984ff2e56d7429b6cee03ad63ffc89a01ad0063b16ee74`.
- Content: one key `images`, uint8 `(1036800, 64, 64, 3)`, stored uncompressed, so
  `dataset.load` memory-maps it. Row order is
  `reshape([6, 6, 2, 3, 3, 40, 40, 64, 64, 3])`: object color, object shape, object size,
  camera height, background color, horizontal axis, vertical axis.

Download, on the Spark:

```sh
mkdir -p /data/personal/datasets/mpi3d
curl -L -C - -o /data/personal/datasets/mpi3d/mpi3d_real.npz \
  https://huggingface.co/datasets/waleedgondal/mpi3d/resolve/main/mpi3d_real.npz
```
