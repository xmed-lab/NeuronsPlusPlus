# Third-party notices

This repository incorporates and builds on the projects below. Their original notices and usage terms continue to apply. This inventory does not grant a repository-wide license.

## Code and bundled resources

- The decoding pipeline builds on [Neurons](https://github.com/xmed-lab/NEURONS), [MindEye2](https://github.com/MedARC-AI/MindEyeV2) and [NeuroClips](https://github.com/gongzix/NeuroClips). The model also references [MaskFormer](https://github.com/facebookresearch/MaskFormer).
- [AnimateDiff](https://github.com/guoyww/AnimateDiff) and [Diffusers](https://github.com/huggingface/diffusers) provide the basis for the 3D UNet, motion modules, control network, decoder blocks and conversion helpers. See the source headers in [animatediff](animatediff/) and the [video decoder](model_variants/video_decoder.py).
- The bundled [Stability AI generative models](https://github.com/Stability-AI/generative-models) source retains its [MIT notice](generative_models/LICENSE-CODE), separate [model terms](generative_models/model_licenses/) and LPIPS [loss](generative_models/sgm/modules/autoencoding/lpips/loss/LICENSE) and [model](generative_models/sgm/modules/autoencoding/lpips/model/LICENSE) notices. The [DejaVu font](generative_models/data/DejaVuSans.ttf) has its own [license](https://dejavu-fonts.github.io/License.html).
- [modeling_git.py](modeling_git.py) credits [BrainCaptioning](https://github.com/enomodnara/BrainCaptioning/blob/main/modeling_git.py) and retains the Microsoft Research and Hugging Face Apache-2.0 header.
- [ConvNeXt](autoencoder/convnext.py) retains Meta's copyright notice. See the [upstream license](https://github.com/facebookresearch/ConvNeXt/blob/main/LICENSE).

## Data, figures and weights

Use the [dataset and checkpoint sources](docs/setup.md) under their respective access agreements. Model weights carry separate terms, including [AnimateDiff](https://huggingface.co/guoyww/animatediff), [Stable Diffusion v1.5](https://huggingface.co/runwayml/stable-diffusion-v1-5) and the underlying fine-tuned models. A mirror provides file provenance only. Confirm the original model terms before use or redistribution.

The figures reproduce selected panels from the Neurons++ manuscript. Stimulus images, annotations, atlases and other third-party materials retain their respective rights. Access to the code does not authorize redistribution of participant data, restricted stimuli, local identifiers or checkpoints.
