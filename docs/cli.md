## bioimageio Command Line Interface

`bioimageio.core` installs a command line interface (CLI) for testing models and other functionality.
You can list all the available commands via:

```bash exec="1" source="console" result="ansi" width="200"
bioimageio --help
```

For concrete examples see [Get started](get_started.md).

For commands that accept a description source, use `--sha256 <digest>` to verify
the description file against its expected SHA-256 checksum.

### Server devices

Install the server dependencies with `pip install "bioimageio.core[gradio-server]"`.
The Gradio server selects devices automatically by default. To run on the CPU, use
`bioimageio server --devices cpu`.
In Python, call `bioimageio.core.remote_backends.gradio.server.main(devices=["cpu"])`.
For direct in-process calls to the server handlers, pass `devices=["cpu"]` to
`predict`, `load_model`, or `test_model`. Device availability and selection depend
on the model backend.

### CLI inputs from file

Save options under their subcommand name in `bioimageio-cli.json` or
`bioimageio-cli.yaml` in the working directory. This example configures `predict`
for a model with a single input tensor.

```yaml
# bioimageio-cli.yaml
predict:
  inputs:
    - inputs/sample-a.tiff
    - inputs/sample-b.tiff
  outputs: "outputs_{model_id}/{output_id}/{sample_id}.tiff"
  blockwise: true
  stats: inputs/dataset_statistics.json
```

Run `bioimageio predict <model-source>` from the same directory. To check the
resolved input and output paths before running inference, add `--preview`.
