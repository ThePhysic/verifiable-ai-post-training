# Attribution and rights

ThePhysic developed VeriRL's task interfaces, bounded model policy, domain verifiers, study protocol, experiment pipeline, and trajectory explorer. The release uses project-authored synthetic records and controlled software fixtures.

The upstream base is Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, from the Qwen team. Its Apache License 2.0 terms accompany the repository's study. [Upstream model and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

Training and inference use PyTorch, Hugging Face Transformers, PEFT, and Safetensors. Figure generation uses Matplotlib. These packages retain their respective upstream licenses. The eight LoRA adapters contain project-trained parameter updates to the pinned base.

Earlier portfolio projects informed state verification and replay, event identity, deterministic numerical evaluation, worker isolation, and adapter integration. The repository's architecture and domain documentation record the inspected revisions and reuse decisions.
