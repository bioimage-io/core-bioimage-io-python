### 0.13.1

- Load, test, and package `pytorch_export` weights saved as `.pt2` archives. Use `add-weights` to export a PyTorch state dict to `.pt2`.
- Support PyTorch 2.16 for state dict and PyTorch Export weights. Use an earlier PyTorch version for TorchScript.
- Bump spec to 0.5.19.0.

### 0.13.0

- rescale inputs to the physical pixel sizes of a model (`scale` and `unit` of its space and time axes)
  and outputs back to the original pixel sizes of the inputs:
  - new `rescale`, `rescale_tolerance` (default 5%) and `rescale_order` (default 2) arguments of `predict`,
    `predict_many`, `create_prediction_pipeline`, `create_remote_prediction_pipeline` and the `predict` CLI command.
  - `rescale` modes: `"auto"` (default: rescale if the input tensors and the model specify physical pixel sizes),
    `"only-inputs"`, `"inputs-and-outputs"` (both fail if pixel sizes are missing) and `"none"`.
  - physical pixel sizes of input tensors are read from `Tensor.get_physical_scale` and
    `Tensor.get_physical_scale_unit` (e.g. set from image file metadata; common unit spellings like 'µm' are understood).
  - pixel sizes within the tolerance are not rescaled; rescaling factors are snapped to integer factors within the
    tolerance and otherwise rounded to fractions with small denominators (with a warning), such that rescaling
    can be computed blockwise (also lazily with known output shapes).
  - integer downscaling uses `skimage.transform.downscale_local_mean`, other factors `skimage.transform.resize`;
    nominal/ordinal data (e.g. labels) is rescaled with nearest neighbor interpolation.
  - rescaled inputs are padded to the next valid input size of the model; outputs are cropped accordingly.
  - new `PredictionPipeline.apply_input_rescaling` and `.apply_output_rescaling` methods and
    `skip_input_rescaling`/`skip_output_rescaling` arguments of the `predict_*` methods.
  - samples of `dataset_for_initial_statistics` are rescaled as well.
  - new module `bioimageio.core.rescaling` (e.g. `rescale_tensor`).
  - new dependency: scikit-image
- `Tensor.set_physical_scale` only stores given (not `None`) scales,
  such that unknown scales are distinguishable from a scale of 1.0.
- StarDist models created with `bioimageio.core.stardist_utils` describe their instance labels with `values: instance_ids`.
- bump spec to 0.5.18.0
- When a model provides multiple weight formats, prediction tries the next format in priority order if loading
  the model or running inference fails. If all formats fail, the error includes the failures from each format.
- Fix minimum size estimates for input axes with a negative `SizeReference.offset`.
- `GradioModelAdapter.test()` and `.load()` raise the server error if the request fails even with
  the model uploaded, instead of returning `None` (`test()`) or failing silently (`load()`);
  `test()` now always returns a `ValidationSummary`.
- Gradio server `test_model` no longer loads a model adapter (default weight format) before running
  the test, so a weight format that fails to load (e.g. a missing dependency of a
  `pytorch_state_dict` architecture) is reported in the validation summary instead of failing the
  request.
- Fix loading TorchScript models with float64 scalar constants on MPS.

### 0.12.1

- support `zero_mean_unit_variance` with `scale: mad`: new measures `SampleMad` and `DatasetMad`
  (unscaled median absolute deviation; dataset MAD exact with `dataset_fits_in_memory=True`,
  otherwise estimated as the mean of sample MADs). Like other statistics, they can be precomputed
  and passed in (e.g. computed on a center region), see `fixed_dataset_statistics` of `create_prediction_pipeline`.
- add `bioimageio.core.stardist_utils` to import and export StarDist models in BioImage.IO format.
- bump spec to 0.5.17.0
- add `--sha256` to CLI commands that accept a resource source.
- support `blockwise` flag of custom processing: `blockwise: false` creates a `CustomProcessingSamplewise` operator
  that is applied to the whole sample (e.g. after output blocks are assembled).
- rename `CustomProcessing` to `CustomProcessingBlockwise` and `SimpleOperator` to `SimpleBlockwiseOperator`
  (and add `SimpleSamplewiseOperator`)
  - apply `CustomProcessingBlockwise` with the output halo during custom postprocessing.
- rename `Tensor.resize_to` to `Tensor.crop_or_pad_to` to avoid confusion with rescaling
  (`Tensor.resize_to` is a deprecated alias)
- sample and dataset statistics exclude padding added to compensate for the model's halo:
  `Tensor.padding` records padding (added by `Tensor.pad`, reduced by indexing, e.g. `Tensor.crop_halo`,
  and mapped from model inputs to outputs by the `PredictionPipeline`); statistics are computed on the
  unpadded region (`Tensor.crop_padding()`). `Sample.padding` and `Sample.crop_padding()` are convenience
  accessors for all members. Previously, e.g. `scale_range` percentiles were computed
  on the padded input, so padded predictions differed from unpadded ones.
- fix lazy prediction for data-dependent output shapes and models with optional inputs.
- fix blockwise prediction for inputs that share an axis ID but have different axis sizes,
  and map input halos to the correct axis IDs.
- fix a race condition when the Gradio server loads models concurrently.

### 0.12.0

- bump spec to 0.5.15.0
- lazy prediction (via dask graph)
- support loading zarr images
- add option to compute (percentile) dataset statistics in-memory
- add experimental caching to disk for `predict()`
- dropped `is_volume` flag from `load_image()`
- added support to load pytorch state dict weights from .safetensors file
- TorchScript-to-ONNX conversion uses the legacy exporter to preserve dynamic shapes; weights are embedded.
- Treat legacy `concatenable: true` axes as applicable, not reproducible.

### 0.11.0

- bump spec to 0.5.12.0
- support ONNX provider choice (as 'devices')
- added experimental bioimageio.core.backends.gradio_backend
- improved prediction pipeline and model adapter interfaces
- support preceding prediction pipelines (`output_of` model input field)

### 0.10.4

- fix postprocessing order
- bump spec to 0.5.10.2

### 0.10.3

- bump spec to 0.5.10.1
- add cellpose flow dynamics op
- allow for precomputed sample statistics
- add `bioimageio.core.io.serialize_stat`
- apply pre-/postprocessing blockwise when possible.
- default to pad input tensors and crop output tensors according to any specified output halos.
  - note: during testing padding/cropping is skipped, i.e. test inputs/outputs are expected to match without padding/cropping
- ONNX model adapter: all available onnx inference providers are tried one by one until one single provider works.
  (Letting onnxruntime 1.23.2 handle backup providers does not work reliably.)
- CLI predict command:
  - add `input`/`output` alias for `inputs`/`outputs` argument.
  - add `devices` argument (with alias device)
- CLI test command:
  - add `device` alias for `devices` argument
- AxisInfo.create(axis, maybe_singleton: bool) -> AxisInfo.create(axis, size: Union[int, AxisSize ])

### 0.10.2

- improve error message when `torch.load(weights_only=True)` fails on non-pure state dicts (#486)
- add spec→runtime integration test for softmax postprocessing (#487)

### 0.10.1

- bump bioimageio.spec library version to 0.5.9.1
- enable Pytorch Metal Performance Shaper (MPS) fallback per default
- improved validation summary status tracking
- broader argument types (e.g. for bioimageio.core.digest_spec.get_tensor())

### 0.10.0

- bump bioimageio.spec library version to 0.5.9.0
- support Keras v3 weights descriptions
- new `bioimageio predict-block-artifacts` command
- add support for stardist postprocessing
- rename `BlockedOperator` to `BlockwiseOperator`

### 0.9.6

- bump bioimageio.spec library version to 0.5.7.4
- increase default reprducibility tolerance
- unify quantile (vs percentile) variable names
- add quantile computation method parameter
- accept `SampleQuantile` or `DatasetQuantile` as `min`/`max` arguments to `proc_ops.Clip`
- save actual output during model testing only if an explicit working directory was specified to produce less clutter

### 0.9.5

- bump bioimageio.spec library version to 0.5.6.0
- improved ONNX export from pytorch state dict or torchscript using torch dynamo
- default `opset_version` for `pytorch_to_onnx`/`torchscript_for_onnx` conversions bumped to 18.

### 0.9.4

- bump bioimageio.spec library version to 0.5.5.6
- Replace `conda activate <env name>` with `conda run -n <env name> python --version`
  when checking if a conda environment exists
  (This is closer to the actual `conda run` command we need and avoids requests by conda to rerun `conda init` (in CI).)
- remove upper xarray pin (use ops from xarray.computation.ops, fallback to xarray.core.ops for older xarray versions)

### 0.9.3

- bump bioimageio.spec library version to 0.5.5.5
- more robust test model reporting
- improved user input axis intepretation
- fixed conda subprocess calls

### 0.9.2

- fix model inference tolerance reporting

### 0.9.1

- fixes:
  - CLI
    - improved handling of summary argument to not create a path with brackets when given a list of paths.
    - improved backward compatibility when runnig tests for models specifying an older bioimageio.core version
      in their environment.
      This is relevant when using `runtime_env="as-described"`.
      It works by simply trying option `--summary` (new option name) and `--summary-path` (outdated option name)

### 0.9.0

- update to [bioimageio.spec 0.5.4.3](https://github.com/bioimage-io/spec-bioimage-io/blob/main/changelog.md#bioimageiospec-0543)

### 0.8.0

- breaking: removed `decimals` argument from bioimageio CLI and `bioimageio.core.commands.test()`
- New feature: `bioimageio.core.test_description` accepts **runtime_env** and **run_command** to test a resource
  using the conda environment described by that resource (or another specified conda env)
- new CLI command: `bioimageio add-weights` (and utility function: bioimageio.core.add_weights)
- removed `bioimageio.core.proc_ops.get_proc_class` in favor of `bioimageio.core.proc_ops.get_proc`
- new CLI command: `bioimageio update-format`
- new CLI command: `bioimageio update-hashes`

### 0.7.0

- breaking:
  - bioimageio CLI now has implicit boolean flags
- non-breaking:
  - use new `ValidationDetail.recommended_env` in `ValidationSummary`
  - improve `get_io_sample_block_metas()`
    - now works for sufficiently large, but not exactly shaped inputs
  - update to support `zipfile.ZipFile` object with bioimageio.spec==0.5.3.5
  - add io helpers `resolve` and `resolve_and_extract`
  - added `enable_determinism` function and **determinism** input argument for testing with seeded
    random generators and optionally (determinsim=="full") instructing DL frameworks to use
    deterministic algorithms.

### 0.6.10

- fix #423

### 0.6.9

- improve bioimageio command line interface (details in #157)
  - add `predict` command
  - package command input `path` is now required

### 0.6.8

- testing model inference will now check all weight formats
  (previously only the first one for which model adapter creation succeeded had been checked)
- fix predict with blocking (Thanks @thodkatz)

### 0.6.7

- `predict()` argument `inputs` may be sample

### 0.6.6

- add aliases to match previous API more closely

### 0.6.5

- improve adapter error messages

### 0.6.4

- add `bioimageio validate-format` command
- improve error messages and display of command results

### 0.6.3

- Fix [#386](https://github.com/bioimage-io/core-bioimage-io-python/issues/386)
- (in model inference testing) stop assuming model inputs are tileable

### 0.6.2

- Fix [#384](https://github.com/bioimage-io/core-bioimage-io-python/issues/384)

### 0.6.1

- Fix [#378](https://github.com/bioimage-io/core-bioimage-io-python/pull/378) (with [#379](https://github.com/bioimage-io/core-bioimage-io-python/pull/379))*

### 0.6.0

- add compatibility with new bioimageio.spec 0.5 (0.5.2post1)
- improve interfaces

### 0.5.10

- [Fix critical bug in predict with tiling](https://github.com/bioimage-io/core-bioimage-io-python/pull/359)
