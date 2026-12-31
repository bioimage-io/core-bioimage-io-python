## Via Conda

The `bioimageio.core` package can be installed from conda-forge via

```console
conda install -c conda-forge bioimageio.core
```

If you do not install any additional deep learning (DL) libraries, you will only be able to use general convenience
functionality, but model inference will be unavailable.
To install additional deep learning libraries add `pytorch`, `onnxruntime`, `keras` or `tensorflow`.

Deep learning frameworks to install alongside `bioimageio.core` include

- [PyTorch](https://pytorch.org/get-started/locally/) supports state dict and PyTorch Export weights. Use PyTorch <2.16 for TorchScript.
- [TensorFlow](https://www.tensorflow.org/install)
- [ONNX Runtime](https://onnxruntime.ai/docs/install/#python-installs)

Example for installing bioimageio.core via conda with additional DL frameworks:

```console
conda install -c conda-forge bioimageio.core pytorch torchvision onnxruntime
```

## Via pip

The package is also available via pip
(e.g. with recommended extras `onnx` and `pytorch`):

```console
pip install "bioimageio.core[pytorch,onnx]"
```
