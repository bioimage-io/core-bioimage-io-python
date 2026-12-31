## Finding a compatible Python environment

Model inference requires `bioimageio.core` and the framework for your model's weights.
For PyTorch and ONNX models, install the corresponding extras.

```bash
pip install "bioimageio.core[pytorch,onnx]"
```

If the model has custom dependencies or you are unsure which framework it needs,
the bioimageio CLI can create and test an environment from the model description.
With [Miniforge](https://github.com/conda-forge/miniforge) or another conda distribution installed,
create an environment for the CLI.

```bash
conda create -n bioimageio -c conda-forge bioimageio.core
conda activate bioimageio
```

Choose a model ID such as `affable-shark`, or a path or URL to a `bioimageio.yaml` or `rdf.yaml` file.
Use `--runtime-env=as-described` to test the model's weight formats in their recommended conda environments.

```bash
bioimageio test affable-shark --runtime-env=as-described
```

The report lists each test result and the conda environment used. Copy the environment name
from a passing result and activate it. The name is the SHA-256 hash of the generated environment YAML.

```bash
conda activate "environment-name-from-report"
```

## Test a model in your active environment { #test-modelenvironment }

With the required framework installed, run the model's tests in your current environment.

```bash
bioimageio test affable-shark
```

To test a local model, replace `affable-shark` with the path to its description file.
The metadata format is documented in [bioimageio.spec](https://bioimage-io.github.io/spec-bioimage-io/).

In Python, call [bioimageio.core.test_description][].

```python
from bioimageio.core import test_description

summary = test_description("affable-shark")
summary.display()
```

## Predict from the CLI { #cli-bioimageio-predict }

Run predictions in a [compatible Python environment](#finding-a-compatible-python-environment).

```bash exec="1" source="console" result="ansi" width="200"
bioimageio predict --help
```

Download the model's example inputs and run a prediction with them.

```bash
bioimageio predict affable-shark --example
```

## Predict from Python { #python-bioimageiocorepredict }

Load the test sample provided by the model description and run a prediction.

```python
from bioimageio.core import load_model_description, predict
from bioimageio.core.digest_spec import get_test_input_sample

model_descr = load_model_description("affable-shark")
input_sample = get_test_input_sample(model_descr)
output_sample = predict(model=model_descr, inputs=input_sample)
```

### Predict on your own data { #python-predict-your-own-data }

For a model with one input tensor, pass the path to your image directly.

```python
from bioimageio.core.digest_spec import create_sample_for_model

input_sample = create_sample_for_model(
    model_descr,
    inputs="path/to/input.tiff",
)
output_sample = predict(model=model_descr, inputs=input_sample)
```

For models with multiple input tensors, pass a dictionary that maps each input tensor ID
in the model description to its image path.

### Prediction options { #python-prediction-options }

- Use [bioimageio.core.predict][] for one sample.
- Use [bioimageio.core.predict_many][] for multiple samples.
- Use [bioimageio.core.create_prediction_pipeline][] to reuse a loaded model and control how inference runs.

When you pass an open prediction pipeline to `predict`, compute the result with
`output_sample.as_numpy()` before closing the pipeline.

## Export PyTorch weights

The `pytorch_export` format stores a PyTorch `ExportedProgram` in a `.pt2` archive. Core exports on CPU for models with required tensor inputs and a forward pass that `torch.export` can capture.

```bash
bioimageio add-weights model/bioimageio.yaml exported-model --source-format pytorch_state_dict --target-format pytorch_export
bioimageio test exported-model --weight-format pytorch_export
```

Use the `pytorch_version` recorded in the weights description to reproduce the export runtime. A package that only provides TorchScript weights can be converted to ONNX in an environment with PyTorch <2.16.

```bash
bioimageio add-weights model/bioimageio.yaml converted-model --source-format torchscript --target-format onnx
```


## More resources { #other-bioimageiocore-functionality }

### CLI commands { #cli-bioimageio-commands }

See the [CLI guide](cli.md) for all commands and configuration options.

### Python API { #python-api-docs }

See the [API reference](api/index.md) for Python functions and classes.
